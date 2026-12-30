mod query;
mod snapshot_cache;

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::Read;
use std::num::NonZeroUsize;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use query::PreparedQuery;
pub(crate) use query::{Query, References, ResolvedQuery};
pub(crate) use snapshot_cache::SnapshotCache;

use crate::embedding::NormalizedEmbedding;
use crate::error::VisionGrepError;
use crate::index::{
    ImageFile, ImageIndex, IndexLocation, IndexSnapshot, IngestEvent, ReconciliationPlan,
    SearchRoot, discover_images, embed_images, ingest_into_index, listed_images,
};
use crate::model::{ArtifactEvent, ArtifactVerification, Models, embedding_contract};
use crate::ranking::{Ranker, Ranking, Thresholds};
use crate::timing::{CacheState, Phase, TimingRecorder};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheMode {
    Use,
    Reindex,
    Disabled,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Candidates {
    Directory(PathBuf),
    FileList { list: PathBuf, dir: Option<PathBuf> },
}

pub(crate) struct SearchRequest {
    query: Query,
    candidates: Candidates,
    top: NonZeroUsize,
    thresholds: Thresholds,
    cache_mode: CacheMode,
    index_path: Option<PathBuf>,
    artifact_verification: ArtifactVerification,
}

impl SearchRequest {
    pub(crate) fn new(
        query: Query,
        candidates: Candidates,
        top: NonZeroUsize,
        thresholds: Thresholds,
        cache_mode: CacheMode,
        index_path: Option<PathBuf>,
        artifact_verification: ArtifactVerification,
    ) -> Self {
        Self {
            query,
            candidates,
            top,
            thresholds,
            cache_mode,
            index_path,
            artifact_verification,
        }
    }

    pub(crate) fn can_use_server(&self) -> bool {
        matches!(self.candidates, Candidates::Directory(_))
            && self.cache_mode != CacheMode::Disabled
            && self.artifact_verification == ArtifactVerification::Fast
    }

    pub(crate) fn is_reindex(&self) -> bool {
        self.cache_mode == CacheMode::Reindex
    }

    pub(crate) fn artifact_verification(&self) -> ArtifactVerification {
        self.artifact_verification
    }

    pub(crate) fn query(&self) -> &Query {
        &self.query
    }

    pub(crate) fn candidates(&self) -> &Candidates {
        &self.candidates
    }

    pub(crate) fn index_path(&self) -> Option<&Path> {
        self.index_path.as_deref()
    }

    pub(crate) fn top(&self) -> NonZeroUsize {
        self.top
    }

    pub(crate) fn thresholds(&self) -> Thresholds {
        self.thresholds
    }
}

pub(crate) enum SearchEvent {
    WaitingForIndex,
    Index(IngestEvent),
    Artifact(ArtifactEvent),
}

pub(crate) struct SearchOutcome {
    pub(crate) ranking: Ranking,
    pub(crate) skipped_unsupported: usize,
    pub(crate) pending_query_write: Option<PendingQueryWrite>,
}

pub(crate) struct PendingQueryWrite {
    index: ImageIndex,
    text: String,
    embedding: NormalizedEmbedding,
}

impl PendingQueryWrite {
    pub(crate) fn persist(mut self) -> Result<(), VisionGrepError> {
        self.index
            .upsert_query_embedding(&self.text, &self.embedding)
    }
}

struct RankedQuery<'a> {
    ranking: Ranking,
    embedding_to_persist: Option<(&'a str, NormalizedEmbedding)>,
}

fn read_file_list(path: &Path) -> Result<Vec<PathBuf>, VisionGrepError> {
    let read_error = |source| VisionGrepError::FileListRead {
        path: path.to_owned(),
        source,
    };
    let bytes = if path == Path::new("-") {
        let mut bytes = Vec::new();
        std::io::stdin()
            .lock()
            .read_to_end(&mut bytes)
            .map_err(read_error)?;
        bytes
    } else {
        std::fs::read(path).map_err(read_error)?
    };
    parse_file_list(path, &bytes)
}

fn parse_file_list(path: &Path, bytes: &[u8]) -> Result<Vec<PathBuf>, VisionGrepError> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for (index, entry) in bytes
        .strip_suffix(&[0])
        .unwrap_or(bytes)
        .split(|&b| b == 0)
        .enumerate()
    {
        if entry.is_empty() {
            return Err(VisionGrepError::EmptyFileListEntry {
                path: path.to_owned(),
                entry: index + 1,
            });
        }
        paths.push(PathBuf::from(OsString::from_vec(entry.to_vec())));
    }
    Ok(paths)
}

fn restore_paths(
    ranking: &mut Ranking,
    root: &SearchRoot,
    mut supplied: HashMap<PathBuf, PathBuf>,
) -> Result<(), VisionGrepError> {
    let results = match ranking {
        Ranking::Matches(results) => results.as_mut_slice(),
        Ranking::NoMatch { closest } => closest.as_mut_slice(),
    };
    for result in results {
        result.path = result
            .path
            .strip_prefix(root.display_path())
            .ok()
            .and_then(|relative| supplied.remove(relative))
            .ok_or_else(|| VisionGrepError::MissingListedPath {
                path: result.path.clone(),
            })?;
    }
    Ok(())
}

/// Coordinates one search and reports progress without depending on terminal presentation.
pub(crate) fn search_with_models(
    request: &SearchRequest,
    models: &Models,
    snapshots: Option<&SnapshotCache>,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<SearchOutcome, VisionGrepError> {
    let path_started = timing.start();
    let (root, paths) = match request.candidates() {
        Candidates::Directory(path) => (resolve_root(path)?, None),
        Candidates::FileList { list, dir } => {
            let paths = read_file_list(list)?;
            let root = match dir {
                Some(dir) => resolve_root(dir)?,
                None => SearchRoot::resolve(Path::new("/"))?,
            };
            (root, Some((paths, dir)))
        }
    };
    let query = request.query.resolve()?;
    timing.record(Phase::PathValidationCanonicalization, path_started);

    if let Some((paths, dir)) = paths {
        let started = timing.start();
        let listed = listed_images(&root, paths)?;
        timing.record(Phase::RecursiveDiscoveryMetadata, started);
        timing.set_corpus_size(listed.files.len());
        let mut outcome = match dir {
            Some(_) => search_cached(
                &root,
                query,
                request,
                models,
                CachedCandidates::Listed(&listed.files),
                on_event,
                timing,
            )?,
            None => search_without_cache(
                &root,
                &listed.files,
                query,
                request,
                models,
                on_event,
                timing,
            )?,
        };
        restore_paths(&mut outcome.ranking, &root, listed.supplied_paths)?;
        outcome.skipped_unsupported = listed.unsupported;
        return Ok(outcome);
    }
    if request.cache_mode == CacheMode::Disabled {
        let files = discover(&root, timing)?;
        return search_without_cache(&root, &files, query, request, models, on_event, timing);
    }

    search_cached(
        &root,
        query,
        request,
        models,
        CachedCandidates::Directory(snapshots),
        on_event,
        timing,
    )
}

fn discover(
    root: &SearchRoot,
    timing: &mut TimingRecorder,
) -> Result<Vec<ImageFile>, VisionGrepError> {
    let started = timing.start();
    let files = discover_images(root)?;
    timing.record(Phase::RecursiveDiscoveryMetadata, started);
    timing.set_corpus_size(files.len());
    Ok(files)
}

/// Embeds every usable image for this invocation without reading or writing the index.
///
/// Model initialization is deferred until an image is present. Text inference loads its model
/// only after at least one corpus image has been embedded.
fn search_without_cache(
    root: &SearchRoot,
    files: &[ImageFile],
    query: ResolvedQuery<'_>,
    request: &SearchRequest,
    models: &Models,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<SearchOutcome, VisionGrepError> {
    timing.set_index_cache_state(CacheState::NotApplicable);
    timing.set_query_cache_state(CacheState::NotApplicable);
    let snapshot = if files.is_empty() {
        IndexSnapshot::default()
    } else {
        embed_images(
            root,
            files,
            models,
            &mut |event| on_event(SearchEvent::Index(event)),
            timing,
        )?
    };
    let prepared = query.prepare(
        root,
        &snapshot,
        None,
        models,
        &mut |event| on_event(SearchEvent::Artifact(event)),
        timing,
    )?;
    Ok(SearchOutcome {
        ranking: rank_query(root, &snapshot, prepared, request, timing).ranking,
        skipped_unsupported: 0,
        pending_query_write: None,
    })
}

fn refresh_index(
    root: &SearchRoot,
    plan: &ReconciliationPlan,
    index: &mut ImageIndex,
    models: &Models,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<(), VisionGrepError> {
    let reconciliation_started = timing.start();
    index.apply_reconciliation(plan)?;
    timing.record(Phase::StaleEntryReconciliation, reconciliation_started);
    let missing = plan.missing();
    if !missing.is_empty() {
        timing.set_index_cache_state(CacheState::Changed);
        ingest_into_index(
            root,
            index,
            missing,
            models,
            &mut |event| on_event(SearchEvent::Index(event)),
            timing,
        )?;
    }
    Ok(())
}

/// Brings a directory's index up to date and prepares both models without running a query.
///
/// Loading the text session installs missing artifacts and warms the optimized graph cache when
/// supported. Later searches reuse indexed image embeddings and can reuse the loaded text
/// session when they use the same server.
pub(crate) fn prepare_index(
    path: &Path,
    index_path: Option<&Path>,
    models: &Models,
    snapshots: Option<&SnapshotCache>,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<usize, VisionGrepError> {
    let started = timing.start();
    let root = resolve_root(path)?;
    timing.record(Phase::PathValidationCanonicalization, started);
    let location = IndexLocation::resolve(root.filesystem_path(), index_path)?;
    if timing.is_enabled() {
        timing.set_index_cache_state(if ImageIndex::exists(&location) {
            CacheState::Hit
        } else {
            CacheState::Absent
        });
    }
    let mut index = ImageIndex::open(
        &location,
        root.filesystem_path(),
        embedding_contract(),
        || {
            on_event(SearchEvent::WaitingForIndex);
        },
        timing,
    )?;
    let files = discover(&root, timing)?;
    current_snapshot(
        &root,
        FileSet::WholeRoot(&files),
        &mut index,
        models,
        snapshots,
        on_event,
        timing,
    )?;
    models.with_text(
        &mut |event| on_event(SearchEvent::Artifact(event)),
        timing,
        |_, _| Ok(()),
    )?;
    let count = index.image_count()?;
    let started = timing.start();
    drop(index);
    timing.record(Phase::IndexClose, started);
    Ok(count)
}

enum CachedCandidates<'a> {
    Directory(Option<&'a SnapshotCache>),
    Listed(&'a [ImageFile]),
}

fn search_cached(
    root: &SearchRoot,
    query: ResolvedQuery<'_>,
    request: &SearchRequest,
    models: &Models,
    candidates: CachedCandidates<'_>,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<SearchOutcome, VisionGrepError> {
    let location = IndexLocation::resolve(root.filesystem_path(), request.index_path())?;
    timing.set_index_cache_state(if request.is_reindex() {
        CacheState::Reindexed
    } else if ImageIndex::exists(&location) {
        CacheState::Hit
    } else {
        CacheState::Absent
    });
    let mut index = ImageIndex::open(
        &location,
        root.filesystem_path(),
        embedding_contract(),
        || {
            on_event(SearchEvent::WaitingForIndex);
        },
        timing,
    )?;
    if request.is_reindex() {
        return search_reindexed(root, query, request, index, models, on_event, timing);
    }

    let snapshot = match candidates {
        CachedCandidates::Directory(snapshots) => {
            let files = discover(root, timing)?;
            current_snapshot(
                root,
                FileSet::WholeRoot(&files),
                &mut index,
                models,
                snapshots,
                on_event,
                timing,
            )?
        }
        CachedCandidates::Listed(files) => {
            let indexed = current_snapshot(
                root,
                FileSet::Listed(files),
                &mut index,
                models,
                None,
                on_event,
                timing,
            )?;
            Arc::new(indexed.subset(files))
        }
    };
    let prepared = query.prepare(
        root,
        &snapshot,
        Some(&index),
        models,
        &mut |event| on_event(SearchEvent::Artifact(event)),
        timing,
    )?;
    let ranked = rank_query(root, &snapshot, prepared, request, timing);
    if let Some((text, embedding)) = ranked.embedding_to_persist {
        return Ok(SearchOutcome {
            ranking: ranked.ranking,
            skipped_unsupported: 0,
            pending_query_write: Some(PendingQueryWrite {
                index,
                text: text.to_owned(),
                embedding,
            }),
        });
    }
    // Closing the last connection checkpoints the write-ahead log and releases the index lock.
    let close_started = timing.start();
    drop(index);
    timing.record(Phase::IndexClose, close_started);
    Ok(SearchOutcome {
        ranking: ranked.ranking,
        skipped_unsupported: 0,
        pending_query_write: None,
    })
}

/// Candidate files and how much of the search root they describe.
#[derive(Clone, Copy)]
enum FileSet<'a> {
    /// Every image under the root, so rows for absent files are stale.
    WholeRoot(&'a [ImageFile]),
    /// Only listed images, so absent files say nothing about their rows.
    Listed(&'a [ImageFile]),
}

fn current_snapshot(
    root: &SearchRoot,
    files: FileSet<'_>,
    index: &mut ImageIndex,
    models: &Models,
    snapshots: Option<&SnapshotCache>,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<Arc<IndexSnapshot>, VisionGrepError> {
    // The index lock covers the version checks, snapshot reads, and reconciliation writes.
    let version = index.images_version()?;
    let snapshot = match snapshots.and_then(|cache| cache.get(index.path(), version)) {
        Some(hit) => hit,
        None => {
            let loaded = Arc::new(load_snapshot(index, root, timing)?);
            if let Some(cache) = snapshots {
                cache.insert(index.path(), version, &loaded);
            }
            loaded
        }
    };
    let detection_started = timing.start();
    let plan = match files {
        FileSet::WholeRoot(files) => snapshot.plan_reconciliation(files),
        FileSet::Listed(files) => snapshot.plan_reconciliation(files).without_deletions(),
    };
    timing.record(Phase::ChangedMissingImageDetection, detection_started);
    if plan.is_empty() {
        return Ok(snapshot);
    }

    refresh_index(root, &plan, index, models, on_event, timing)?;
    let refreshed_version = index.images_version()?;
    if refreshed_version == version {
        return Ok(snapshot);
    }

    drop(snapshot);
    let snapshot = Arc::new(load_snapshot(index, root, timing)?);
    if let Some(cache) = snapshots {
        cache.insert(index.path(), refreshed_version, &snapshot);
    }
    Ok(snapshot)
}

fn search_reindexed(
    root: &SearchRoot,
    query: ResolvedQuery<'_>,
    request: &SearchRequest,
    index: ImageIndex,
    models: &Models,
    on_event: &mut impl FnMut(SearchEvent),
    timing: &mut TimingRecorder,
) -> Result<SearchOutcome, VisionGrepError> {
    let files = discover(root, timing)?;
    let started = timing.start();
    let mut staged = index.stage(root.filesystem_path(), embedding_contract())?;
    timing.record(Phase::IndexOpenSchemaInitialization, started);
    let index = staged.index_mut();
    if !files.is_empty() {
        ingest_into_index(
            root,
            index,
            &files,
            models,
            &mut |event| on_event(SearchEvent::Index(event)),
            timing,
        )?;
    }
    let snapshot = load_snapshot(index, root, timing)?;
    let prepared = query.prepare(
        root,
        &snapshot,
        Some(index),
        models,
        &mut |event| on_event(SearchEvent::Artifact(event)),
        timing,
    )?;
    let ranked = rank_query(root, &snapshot, prepared, request, timing);
    if let Some((text, embedding)) = ranked.embedding_to_persist {
        let write_started = timing.start();
        index.upsert_query_embedding(text, &embedding)?;
        timing.record(Phase::QueryCacheWrite, write_started);
    }
    drop(snapshot);
    let installation_started = timing.start();
    staged.install()?;
    timing.record(Phase::IndexInstallation, installation_started);
    Ok(SearchOutcome {
        ranking: ranked.ranking,
        skipped_unsupported: 0,
        pending_query_write: None,
    })
}

fn load_snapshot(
    index: &ImageIndex,
    root: &SearchRoot,
    timing: &mut TimingRecorder,
) -> Result<IndexSnapshot, VisionGrepError> {
    let started = timing.start();
    let snapshot = index.load_snapshot(root.display_path())?;
    timing.record(Phase::CachedVectorLoadingDeserialization, started);
    Ok(snapshot)
}

fn rank_query<'a>(
    root: &SearchRoot,
    snapshot: &IndexSnapshot,
    prepared: Option<PreparedQuery<'a>>,
    request: &SearchRequest,
    timing: &mut TimingRecorder,
) -> RankedQuery<'a> {
    let Some(prepared) = prepared else {
        return RankedQuery {
            ranking: Ranking::NoMatch { closest: None },
            embedding_to_persist: None,
        };
    };
    let thresholds = request.thresholds;
    let with_text = |ranking, text: query::TextQuery<'a>| RankedQuery {
        ranking,
        embedding_to_persist: text.text_to_persist.map(|query| (query, text.embedding)),
    };
    match prepared {
        PreparedQuery::Image(image) => RankedQuery {
            ranking: Ranker::new(&image.embeddings, request.top, thresholds.image).rank(
                root,
                snapshot,
                &image.excluded_rows,
                timing,
            ),
            embedding_to_persist: None,
        },
        PreparedQuery::Text(text) => {
            let ranking = Ranker::new(
                std::slice::from_ref(&text.embedding),
                request.top,
                thresholds.text,
            )
            .rank(root, snapshot, &[], timing);
            with_text(ranking, text)
        }
        PreparedQuery::TextAndImage { text, image } => {
            let ranking = Ranker::new(&image.embeddings, request.top, thresholds.image)
                .rank_with_text(
                    &text.embedding,
                    thresholds.text,
                    root,
                    snapshot,
                    &image.excluded_rows,
                    timing,
                );
            with_text(ranking, text)
        }
    }
}

pub(crate) fn resolve_root(path: &Path) -> Result<SearchRoot, VisionGrepError> {
    validate_search_path(path)?;
    SearchRoot::resolve(path)
}

fn validate_search_path(path: &Path) -> Result<(), VisionGrepError> {
    if !path.exists() {
        return Err(VisionGrepError::SearchPathMissing {
            path: path.to_owned(),
        });
    }

    if !path.is_dir() {
        return Err(VisionGrepError::SearchPathNotDirectory {
            path: path.to_owned(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;
    use std::time::UNIX_EPOCH;

    use image::{Rgb, RgbImage};
    use rusqlite::{Connection, params};

    use super::*;

    #[test]
    fn file_list_preserves_native_bytes_and_only_allows_one_trailing_nul() {
        let path = Path::new("-");
        assert!(parse_file_list(path, b"").unwrap().is_empty());
        for input in [b"a\0b\xff".as_slice(), b"a\0b\xff\0"] {
            let paths = parse_file_list(path, input).unwrap();
            assert_eq!(paths.len(), 2);
            assert_eq!(paths[0], Path::new("a"));
            assert_eq!(paths[1].as_os_str().as_bytes(), b"b\xff");
        }
        for input in [b"\0".as_slice(), b"\0a", b"a\0\0", b"a\0\0b"] {
            assert!(matches!(
                parse_file_list(path, input),
                Err(VisionGrepError::EmptyFileListEntry { .. })
            ));
        }
    }

    #[test]
    fn restores_supplied_spelling_for_matches_and_closest() {
        let root = SearchRoot::resolve(Path::new("/")).unwrap();
        let result = crate::ranking::SearchResult {
            path: "/photos/a.jpg".into(),
            score: 0.3,
            terms: None,
        };
        for mut ranking in [
            Ranking::Matches(vec![result.clone()]),
            Ranking::NoMatch {
                closest: Some(result),
            },
        ] {
            restore_paths(
                &mut ranking,
                &root,
                HashMap::from([("photos/a.jpg".into(), "./alias.jpg".into())]),
            )
            .unwrap();
            let restored = match &ranking {
                Ranking::Matches(results) => &results[0],
                Ranking::NoMatch { closest } => closest.as_ref().unwrap(),
            };
            assert_eq!(restored.path.as_os_str(), "./alias.jpg");
        }
    }

    fn search(
        request: &SearchRequest,
        on_event: &mut impl FnMut(SearchEvent),
        timing: &mut TimingRecorder,
    ) -> Result<Ranking, VisionGrepError> {
        let models = Models::new(request.artifact_verification());
        let outcome = search_with_models(request, &models, None, on_event, timing)?;
        if let Some(write) = outcome.pending_query_write {
            write.persist()?;
        }
        Ok(outcome.ranking)
    }

    fn write_image(path: &Path) {
        RgbImage::from_pixel(16, 16, Rgb([120, 30, 90]))
            .save(path)
            .unwrap();
    }

    fn embedding() -> NormalizedEmbedding {
        let mut values = vec![0.0; crate::embedding::EMBEDDING_DIM];
        values[0] = 1.0;
        NormalizedEmbedding::from_model_output(values).unwrap()
    }

    fn seed_index(root: &Path, paths: &[&Path]) -> IndexLocation {
        let canonical_root = root.canonicalize().unwrap();
        let location = IndexLocation::resolve(&canonical_root, None).unwrap();
        ImageIndex::open(
            &location,
            &canonical_root,
            embedding_contract(),
            || {},
            &mut TimingRecorder::disabled(crate::model::timing_metadata()),
        )
        .unwrap();
        let mut connection = Connection::open(location.path()).unwrap();
        let transaction = connection.transaction().unwrap();
        for path in paths {
            let metadata = fs::metadata(root.join(path)).unwrap();
            let mtime_ns = i64::try_from(
                metadata
                    .modified()
                    .unwrap()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
            )
            .unwrap();
            transaction
                .execute(
                    "INSERT INTO images (path, mtime_ns, size, embedding) VALUES (?1, ?2, ?3, ?4)",
                    params![
                        path.as_os_str().as_bytes(),
                        mtime_ns,
                        i64::try_from(metadata.len()).unwrap(),
                        embedding().to_le_bytes()
                    ],
                )
                .unwrap();
        }
        transaction
            .execute(
                "UPDATE metadata SET value = randomblob(16) WHERE key = 'images_version'",
                [],
            )
            .unwrap();
        transaction.commit().unwrap();
        location
    }

    fn image_request(root: &Path, query: &Path, cache_mode: CacheMode) -> SearchRequest {
        SearchRequest::new(
            Query::Image(query.to_owned().into()),
            Candidates::Directory(root.to_owned()),
            NonZeroUsize::MIN,
            Thresholds::default(),
            cache_mode,
            None,
            ArtifactVerification::Fast,
        )
    }

    #[test]
    fn indexed_image_queries_reuse_embeddings_and_exclude_the_resolved_query() {
        let directory = tempfile::tempdir().unwrap();
        let query_path = directory.path().join("query.png");
        let duplicate_path = directory.path().join("duplicate.png");
        write_image(&query_path);
        fs::copy(&query_path, &duplicate_path).unwrap();
        let location = seed_index(
            directory.path(),
            &[Path::new("query.png"), Path::new("duplicate.png")],
        );
        let aliases = tempfile::tempdir().unwrap();
        let alias = aliases.path().join("alias.png");
        std::os::unix::fs::symlink(&query_path, &alias).unwrap();

        for query in [&query_path, &alias] {
            let request = image_request(&directory.path().join("."), query, CacheMode::Use);
            let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
            let results = search(
                &request,
                &mut |_| panic!("cached search should not load models or ingest images"),
                &mut timing,
            )
            .unwrap();
            let results = results.matches();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].path, directory.path().join("./duplicate.png"));
            assert_eq!(results[0].score, 1.0);
            assert_eq!(timing.phase_invocations(Phase::ModelSessionConstruction), 0);
        }
        let index = ImageIndex::open(
            &location,
            &directory.path().canonicalize().unwrap(),
            embedding_contract(),
            || {},
            &mut TimingRecorder::disabled(crate::model::timing_metadata()),
        )
        .unwrap();
        assert_eq!(index.load_snapshot(directory.path()).unwrap().len(), 2);
        let connection = Connection::open(location.path()).unwrap();
        assert_eq!(
            connection
                .query_row("SELECT COUNT(*) FROM queries", [], |row| row
                    .get::<_, i64>(0))
                .unwrap(),
            0
        );
    }

    #[test]
    fn cached_search_reuses_and_refreshes_snapshots() {
        let directory = tempfile::tempdir().unwrap();
        let query = directory.path().join("query.png");
        let candidate = directory.path().join("candidate.png");
        write_image(&query);
        fs::copy(&query, &candidate).unwrap();
        seed_index(
            directory.path(),
            &[Path::new("query.png"), Path::new("candidate.png")],
        );
        let request = image_request(directory.path(), &query, CacheMode::Use);
        let models = Models::new(ArtifactVerification::Fast);
        let cache = SnapshotCache::new();
        let run = || {
            let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
            let outcome = search_with_models(
                &request,
                &models,
                Some(&cache),
                &mut |_| panic!("search should reuse indexed embeddings"),
                &mut timing,
            )
            .unwrap();
            (
                outcome.ranking.matches().len(),
                timing.phase_invocations(Phase::CachedVectorLoadingDeserialization),
            )
        };

        assert_eq!(run(), (1, 1));
        assert_eq!(run(), (1, 0));

        fs::remove_file(&candidate).unwrap();
        assert_eq!(run(), (0, 1));
        assert_eq!(run(), (0, 0));

        fs::copy(&query, &candidate).unwrap();
        seed_index(directory.path(), &[Path::new("candidate.png")]);
        assert_eq!(run(), (1, 1));
        assert_eq!(run(), (1, 0));
    }

    #[test]
    fn a_corpus_containing_only_the_query_returns_no_matches() {
        let directory = tempfile::tempdir().unwrap();
        let query = directory.path().join("query.png");
        write_image(&query);
        seed_index(directory.path(), &[Path::new("query.png")]);
        let request = image_request(directory.path(), &query, CacheMode::Use);
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        assert!(matches!(
            search(
                &request,
                &mut |_| panic!("unexpected model load"),
                &mut timing
            )
            .unwrap(),
            Ranking::NoMatch { closest: None }
        ));
    }

    #[test]
    fn invalid_query_images_fail_even_for_empty_searches() {
        let images = tempfile::tempdir().unwrap();
        let corrupt = images.path().join("corrupt.png");
        fs::write(&corrupt, b"not an image").unwrap();
        let missing = images.path().join("missing.png");
        for mode in [CacheMode::Use, CacheMode::Reindex, CacheMode::Disabled] {
            let root = tempfile::tempdir().unwrap();
            for query in [&corrupt, &missing, &images.path().to_owned()] {
                let request = image_request(root.path(), query, mode);
                let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
                let result = search(
                    &request,
                    &mut |_| panic!("invalid query should not need models"),
                    &mut timing,
                );
                assert!(matches!(
                    result,
                    Err(VisionGrepError::ImageDecode { .. }
                        | VisionGrepError::QueryImageOpen { .. }
                        | VisionGrepError::QueryImageNotFile { .. })
                ));
                assert_eq!(timing.phase_invocations(Phase::ModelSessionConstruction), 0);
            }
        }
    }

    #[test]
    fn external_query_does_not_populate_an_empty_index() {
        let images = tempfile::tempdir().unwrap();
        let query = images.path().join("external.png");
        write_image(&query);
        for mode in [CacheMode::Use, CacheMode::Reindex, CacheMode::Disabled] {
            let root = tempfile::tempdir().unwrap();
            let request = image_request(root.path(), &query, mode);
            let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
            assert!(matches!(
                search(
                    &request,
                    &mut |_| panic!("empty corpus should not need models"),
                    &mut timing
                )
                .unwrap(),
                Ranking::NoMatch { closest: None }
            ));
            let location = IndexLocation::resolve(root.path(), None).unwrap();
            if mode == CacheMode::Disabled {
                assert!(!location.path().exists());
            } else {
                let index = ImageIndex::open(
                    &location,
                    &root.path().canonicalize().unwrap(),
                    embedding_contract(),
                    || {},
                    &mut TimingRecorder::disabled(crate::model::timing_metadata()),
                )
                .unwrap();
                assert!(index.load_snapshot(root.path()).unwrap().is_empty());
            }
        }
        assert_eq!(fs::read_dir(images.path()).unwrap().count(), 1);
    }

    #[test]
    fn cached_text_queries_keep_the_existing_no_model_path() {
        let directory = tempfile::tempdir().unwrap();
        write_image(&directory.path().join("image.png"));
        let location = seed_index(directory.path(), &[Path::new("image.png")]);
        let mut index = ImageIndex::open(
            &location,
            &directory.path().canonicalize().unwrap(),
            embedding_contract(),
            || {},
            &mut TimingRecorder::disabled(crate::model::timing_metadata()),
        )
        .unwrap();
        index.upsert_query_embedding("robot", &embedding()).unwrap();
        drop(index);
        let request = SearchRequest::new(
            Query::Text("robot".to_owned()),
            Candidates::Directory(directory.path().to_owned()),
            NonZeroUsize::new(5).unwrap(),
            Thresholds::default(),
            CacheMode::Use,
            None,
            ArtifactVerification::Fast,
        );
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        assert_eq!(
            search(
                &request,
                &mut |_| panic!("text query is cached"),
                &mut timing
            )
            .unwrap()
            .matches()
            .len(),
            1
        );
    }

    #[test]
    fn pending_query_write_persists_and_releases_the_index() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let location = IndexLocation::resolve(&root, None).unwrap();
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let mut open = || {
            ImageIndex::open(
                &location,
                &root,
                embedding_contract(),
                || panic!("index should be unlocked"),
                &mut timing,
            )
            .unwrap()
        };

        let index = open();
        assert!(index.query_embedding("robot").unwrap().is_none());
        PendingQueryWrite {
            index,
            text: "robot".to_owned(),
            embedding: embedding(),
        }
        .persist()
        .unwrap();

        assert_eq!(open().query_embedding("robot").unwrap(), Some(embedding()));
    }

    #[test]
    fn custom_index_supports_a_read_only_empty_search_root() {
        let root = tempfile::tempdir().unwrap();
        let index_directory = tempfile::tempdir().unwrap();
        let index_path = index_directory.path().join("index.db");
        let original_permissions = fs::metadata(root.path()).unwrap().permissions();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o555)).unwrap();
        let request = SearchRequest::new(
            Query::Text("robot".to_owned()),
            Candidates::Directory(root.path().to_owned()),
            NonZeroUsize::new(5).unwrap(),
            Thresholds::default(),
            CacheMode::Use,
            Some(index_path.clone()),
            ArtifactVerification::Fast,
        );
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());

        let results = search(&request, &mut |_| {}, &mut timing);
        fs::set_permissions(root.path(), original_permissions).unwrap();

        assert!(matches!(
            results.unwrap(),
            Ranking::NoMatch { closest: None }
        ));
        assert!(index_path.exists());
        assert!(!root.path().join(".visiongrep.db").exists());
    }
}
