use std::path::{Path, PathBuf};

use crate::embedding::{NormalizedEmbedding, embed_prepared_image, embed_text, prepare_image};
use crate::error::VisionGrepError;
use crate::index::{ImageIndex, IndexSnapshot, SearchRoot};
use crate::model::{ArtifactEvent, Models};
use crate::timing::{CacheState, Phase, TimingRecorder};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Query {
    Text(String),
    Image(PathBuf),
    TextAndImage { text: String, image: PathBuf },
}

/// A query whose image path is canonical and names a readable regular file.
pub(crate) enum ResolvedQuery<'a> {
    Text(&'a str),
    Image(PathBuf),
    TextAndImage { text: &'a str, image: PathBuf },
}

pub(super) struct ImageQuery {
    pub(super) embedding: NormalizedEmbedding,
    pub(super) excluded_row: Option<usize>,
}

pub(super) struct TextQuery<'a> {
    pub(super) embedding: NormalizedEmbedding,
    pub(super) text_to_persist: Option<&'a str>,
}

pub(super) enum PreparedQuery<'a> {
    Image(ImageQuery),
    Text(TextQuery<'a>),
    TextAndImage {
        text: TextQuery<'a>,
        image: ImageQuery,
    },
}

impl Query {
    pub(crate) fn resolve(&self) -> Result<ResolvedQuery<'_>, VisionGrepError> {
        match self {
            Self::Text(text) => Ok(ResolvedQuery::Text(text)),
            Self::Image(path) => Ok(ResolvedQuery::Image(resolve_image(path)?)),
            Self::TextAndImage { text, image } => Ok(ResolvedQuery::TextAndImage {
                text,
                image: resolve_image(image)?,
            }),
        }
    }
}

fn resolve_image(path: &Path) -> Result<PathBuf, VisionGrepError> {
    let open_error = |source| VisionGrepError::QueryImageOpen {
        path: path.to_owned(),
        source,
    };
    let canonical = path.canonicalize().map_err(open_error)?;
    if !std::fs::metadata(&canonical).map_err(open_error)?.is_file() {
        return Err(VisionGrepError::QueryImageNotFile {
            path: path.to_owned(),
        });
    }
    // A cache hit must still reject an inaccessible query. Check the file type first
    // so opening a pipe or other special file cannot block waiting for a writer.
    std::fs::File::open(&canonical).map_err(open_error)?;
    Ok(canonical)
}

impl<'a> ResolvedQuery<'a> {
    /// Obtains a query embedding and identifies the query image to exclude from ranking.
    ///
    /// Candidates must reflect the current corpus. The optional index caches text queries only;
    /// image queries reuse a candidate embedding or remain transient. An empty corpus still
    /// validates an external image, but does not require model loading or inference.
    pub(super) fn prepare(
        self,
        root: &SearchRoot,
        images: &IndexSnapshot,
        index: Option<&ImageIndex>,
        models: &Models,
        on_event: &mut impl FnMut(ArtifactEvent),
        timing: &mut TimingRecorder,
    ) -> Result<Option<PreparedQuery<'a>>, VisionGrepError> {
        let (text, image) = match self {
            Self::Text(_) if images.is_empty() => return Ok(None),
            Self::Text(text) => (text, None),
            Self::Image(path) => {
                return Ok(prepare_image_query(
                    &path, root, images, index, models, on_event, timing,
                )?
                .map(PreparedQuery::Image));
            }
            Self::TextAndImage { text, image } => {
                let Some(image) =
                    prepare_image_query(&image, root, images, index, models, on_event, timing)?
                else {
                    return Ok(None);
                };
                if images.len() == 1 && image.excluded_row.is_some() {
                    return Ok(None);
                }
                (text, Some(image))
            }
        };
        let (embedding, needs_persisting) = prepare_text(text, index, models, on_event, timing)?;
        let text = TextQuery {
            embedding,
            text_to_persist: needs_persisting.then_some(text),
        };
        Ok(Some(match image {
            Some(image) => PreparedQuery::TextAndImage { text, image },
            None => PreparedQuery::Text(text),
        }))
    }
}

fn prepare_image_query(
    path: &Path,
    root: &SearchRoot,
    images: &IndexSnapshot,
    index: Option<&ImageIndex>,
    models: &Models,
    on_event: &mut impl FnMut(ArtifactEvent),
    timing: &mut TimingRecorder,
) -> Result<Option<ImageQuery>, VisionGrepError> {
    timing.set_query_cache_state(CacheState::NotApplicable);
    // Discovery does not follow symlinks. The canonical query path can also match
    // when supplied through a symlink or a differently spelled search root.
    let excluded_row = path
        .strip_prefix(root.filesystem_path())
        .ok()
        .and_then(|relative_path| images.find(relative_path));
    let embedding = match excluded_row {
        Some(row) => {
            if index.is_some() {
                timing.set_query_cache_state(CacheState::Hit);
            }
            images.copy_embedding(row)
        }
        None => {
            // A corrupt query is an error even when there are no candidates to rank.
            let prepared = prepare_image(path, timing.is_enabled())?;
            if images.is_empty() {
                return Ok(None);
            }
            // Only discovered corpus images belong in the persistent image index.
            models.with_vision(on_event, timing, |session, timing| {
                embed_prepared_image(prepared, session, timing)
            })?
        }
    };
    Ok(Some(ImageQuery {
        embedding,
        excluded_row,
    }))
}

fn prepare_text(
    text: &str,
    index: Option<&ImageIndex>,
    models: &Models,
    on_event: &mut impl FnMut(ArtifactEvent),
    timing: &mut TimingRecorder,
) -> Result<(NormalizedEmbedding, bool), VisionGrepError> {
    if let Some(embedding) = models.cached_query_embedding(text) {
        timing.set_query_cache_state(CacheState::MemoryHit);
        return Ok((embedding, false));
    }
    if let Some(index) = index {
        let lookup_started = timing.start();
        let cached = index.query_embedding(text)?;
        timing.record(Phase::QueryCacheLookup, lookup_started);
        if let Some(embedding) = cached {
            models.remember_query_embedding(text, &embedding);
            timing.set_query_cache_state(CacheState::Hit);
            return Ok((embedding, false));
        }
    }

    timing.set_query_cache_state(CacheState::Miss);
    let embedding = models.with_text(on_event, timing, |session, timing| {
        embed_text(text, session, timing)
    })?;
    models.remember_query_embedding(text, &embedding);
    Ok((embedding, index.is_some()))
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::fs;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use super::*;
    use crate::index::IndexLocation;
    use crate::model::{ArtifactVerification, embedding_contract, timing_metadata};

    fn embedding() -> NormalizedEmbedding {
        let mut values = vec![0.0; crate::embedding::EMBEDDING_DIM];
        values[0] = 1.0;
        NormalizedEmbedding::from_model_output(values).unwrap()
    }

    fn open_index(root: &Path) -> (IndexLocation, ImageIndex) {
        let root = root.canonicalize().unwrap();
        let location = IndexLocation::resolve(&root, None).unwrap();
        let index = ImageIndex::open(
            &location,
            &root,
            embedding_contract(),
            || {},
            &mut TimingRecorder::disabled(timing_metadata()),
        )
        .unwrap();
        (location, index)
    }

    #[test]
    fn text_memory_hit_skips_sqlite_with_or_without_an_index() {
        let directory = tempfile::tempdir().unwrap();
        let (location, index) = open_index(directory.path());
        let models = Models::new(ArtifactVerification::Fast);
        let expected = embedding();
        models.remember_query_embedding("robot", &expected);

        for index in [Some(&index), None] {
            let mut timing = TimingRecorder::new(true, timing_metadata());
            let (actual, needs_persisting) = prepare_text(
                "robot",
                index,
                &models,
                &mut |_| panic!("text query is cached in memory"),
                &mut timing,
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert!(!needs_persisting);
            assert_eq!(timing.phase_invocations(Phase::QueryCacheLookup), 0);
            let served = serde_json::to_value(timing.into_served().unwrap()).unwrap();
            assert_eq!(served["query_cache_state"], "memory_hit");
        }

        let connection = rusqlite::Connection::open(location.path()).unwrap();
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM queries", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn text_sqlite_hit_populates_the_memory_cache() {
        let directory = tempfile::tempdir().unwrap();
        let (_, mut index) = open_index(directory.path());
        let models = Models::new(ArtifactVerification::Fast);
        let expected = embedding();
        index.upsert_query_embedding("robot", &expected).unwrap();

        let mut timing = TimingRecorder::new(true, timing_metadata());
        let (actual, needs_persisting) = prepare_text(
            "robot",
            Some(&index),
            &models,
            &mut |_| panic!("text query is cached in SQLite"),
            &mut timing,
        )
        .unwrap();
        assert_eq!(actual, expected);
        assert!(!needs_persisting);
        assert_eq!(models.cached_query_embedding("robot"), Some(expected));
        let served = serde_json::to_value(timing.into_served().unwrap()).unwrap();
        assert_eq!(served["query_cache_state"], "hit");
    }

    #[test]
    fn no_cache_reuses_an_in_memory_query_and_preserves_native_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = SearchRoot::resolve(directory.path()).unwrap();
        let query_name = Path::new(OsStr::from_bytes(b"query-\xff.png"));
        let query = root.image_path(query_name);
        let images = IndexSnapshot::from_test_images(vec![
            (query_name.to_owned(), embedding()),
            (PathBuf::from("duplicate.png"), embedding()),
        ]);
        let models = Models::new(ArtifactVerification::Fast);
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let prepared = ResolvedQuery::Image(query)
            .prepare(
                &root,
                &images,
                None,
                &models,
                &mut |_| panic!("query embedding is already available"),
                &mut timing,
            )
            .unwrap()
            .unwrap();

        let PreparedQuery::Image(prepared) = prepared else {
            panic!("expected image query")
        };
        let excluded_row = prepared.excluded_row.unwrap();
        assert_eq!(images.relative_path(excluded_row), query_name);
        assert_eq!(prepared.embedding, embedding());
        assert!(!directory.path().join(".visiongrep.db").exists());
    }

    #[test]
    fn image_query_resolution_uses_the_canonical_file_identity() {
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("image.png");
        let alias = directory.path().join("alias.png");
        fs::write(&image, []).unwrap();
        std::os::unix::fs::symlink(&image, &alias).unwrap();

        let query = Query::Image(alias);
        let ResolvedQuery::Image(resolved) = query.resolve().unwrap() else {
            panic!("expected an image query");
        };
        assert_eq!(resolved, image.canonicalize().unwrap());

        assert!(matches!(
            Query::Image(directory.path().to_owned()).resolve(),
            Err(VisionGrepError::QueryImageNotFile { .. })
        ));
        assert!(matches!(
            Query::Image(directory.path().join("missing.png")).resolve(),
            Err(VisionGrepError::QueryImageOpen { .. })
        ));
    }
}
