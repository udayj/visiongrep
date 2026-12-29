use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, params};
use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::embedding::{EmbeddingContract, NormalizedEmbedding};
use crate::error::VisionGrepError;
use crate::timing::{Phase, TimingRecorder};

use super::scan::ImageFile;
use super::snapshot::{IndexSnapshot, ReconciliationPlan};

const EMBEDDING_CACHE_VERSION: i64 = 4;
const INDEX_FILE_NAME: &str = ".visiongrep.db";
const REINDEX_FILE_PREFIX: &str = ".visiongrep.db.reindex-";
const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const ROOT_METADATA_KEY: &str = "search_root";
const IMAGES_VERSION_METADATA_KEY: &str = "images_version";
const IMAGE_CONTRACT_METADATA_KEY: &str = "image_embedding_contract";
const QUERY_CONTRACT_METADATA_KEY: &str = "query_embedding_contract";

#[cfg(test)]
fn test_contract() -> EmbeddingContract {
    EmbeddingContract {
        image: "test-image-contract",
        query: "test-query-contract",
    }
}

#[derive(Debug, Clone)]
pub(crate) struct IndexLocation {
    path: PathBuf,
}

impl IndexLocation {
    /// Resolves custom relative paths against the process working directory.
    ///
    /// Resolves aliases so a database and its lock always use the same filesystem location.
    pub(crate) fn resolve(
        search_root: &Path,
        custom_path: Option<&Path>,
    ) -> Result<Self, VisionGrepError> {
        let Some(custom_path) = custom_path else {
            return Self::validate(search_root.join(INDEX_FILE_NAME));
        };
        if custom_path.file_name().is_none() {
            return Err(VisionGrepError::IndexPathWithoutFileName {
                path: custom_path.to_owned(),
            });
        }
        let path = if custom_path.is_absolute() {
            custom_path.to_owned()
        } else {
            std::env::current_dir()
                .map_err(VisionGrepError::Io)?
                .join(custom_path)
        };
        let parent = path
            .parent()
            .ok_or_else(|| VisionGrepError::IndexPathWithoutFileName { path: path.clone() })?;
        let canonical_parent =
            parent
                .canonicalize()
                .map_err(|source| VisionGrepError::IndexFile {
                    operation: "resolving index parent directory",
                    path: parent.to_owned(),
                    source,
                })?;
        let file_name = path
            .file_name()
            .ok_or_else(|| VisionGrepError::IndexPathWithoutFileName { path: path.clone() })?;
        Self::validate(canonical_parent.join(file_name))
    }

    fn validate(mut path: PathBuf) -> Result<Self, VisionGrepError> {
        let path_error = |operation, path: &Path, source| VisionGrepError::IndexFile {
            operation,
            path: path.to_owned(),
            source,
        };
        let mut metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => Some(metadata),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(path_error("inspecting index path", &path, error)),
        };
        if metadata
            .as_ref()
            .is_some_and(|metadata| metadata.is_symlink())
        {
            path = path
                .canonicalize()
                .map_err(|error| path_error("resolving index symlink", &path, error))?;
            metadata = Some(
                fs::metadata(&path)
                    .map_err(|error| path_error("inspecting index path", &path, error))?,
            );
        }
        if metadata.as_ref().is_some_and(|metadata| metadata.is_dir()) {
            return Err(VisionGrepError::IndexPathIsDirectory { path });
        }
        // Hard links have no single sibling lock path. Reserve .lock so reindex cannot replace one.
        if metadata.is_some_and(|metadata| !metadata.is_file() || metadata.nlink() != 1)
            || path.as_os_str().as_bytes().ends_with(b".lock")
        {
            return Err(path_error(
                "validating index path",
                &path,
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a regular database with one link and a name that does not end in .lock",
                ),
            ));
        }
        Ok(Self { path })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

pub(super) enum ImageUpdate {
    Upsert {
        file: ImageFile,
        embedding: NormalizedEmbedding,
    },
    Delete {
        relative_path: PathBuf,
    },
}

pub(crate) struct ImageIndex {
    conn: Connection,
    path: PathBuf,
    lock: Option<IndexLock>,
}

struct IndexLock {
    _file: File,
}

impl IndexLock {
    fn acquire(path: &Path, on_wait: impl FnOnce()) -> Result<Self, VisionGrepError> {
        let mut name = path.as_os_str().to_os_string();
        name.push(".lock");
        let path = PathBuf::from(name);
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .and_then(|file| {
                match file.try_lock() {
                    Ok(()) => {}
                    Err(fs::TryLockError::WouldBlock) => {
                        on_wait();
                        file.lock()?;
                    }
                    Err(fs::TryLockError::Error(source)) => return Err(source),
                }
                Ok(file)
            })
            .map_err(|source| VisionGrepError::IndexLock { path, source })?;
        Ok(Self { _file: file })
    }
}

/// A complete replacement index that remains invisible until it is verified and installed.
///
/// The temporary file lives beside the active database, so installing it is a same-filesystem
/// rename. Dropping this value after any build error removes the staged database and leaves the
/// active index untouched.
pub(crate) struct StagedImageIndex {
    index: ImageIndex,
    temporary: NamedTempFile,
    destination: PathBuf,
    _lock: Option<IndexLock>,
}

impl ImageIndex {
    pub(crate) fn exists(location: &IndexLocation) -> bool {
        location.path.exists()
    }

    /// Locks the index, waiting for another holder if needed, then opens it and checks its schema.
    pub(crate) fn open(
        location: &IndexLocation,
        search_root: &Path,
        contract: EmbeddingContract,
        on_wait: impl FnOnce(),
        timing: &mut TimingRecorder,
    ) -> Result<Self, VisionGrepError> {
        let lock_started = timing.start();
        let lock = IndexLock::acquire(location.path(), on_wait)?;
        timing.record(Phase::IndexLockWait, lock_started);
        let open_started = timing.start();
        let conn = Connection::open(location.path())?;
        let mut index =
            Self::from_connection(conn, location.path().to_owned(), search_root, contract)?;
        index.lock = Some(lock);
        timing.record(Phase::IndexOpenSchemaInitialization, open_started);
        Ok(index)
    }

    #[cfg(test)]
    fn in_memory() -> Result<Self, VisionGrepError> {
        let conn = Connection::open_in_memory()?;
        Self::from_connection(
            conn,
            PathBuf::from("<memory>"),
            Path::new("/test-root"),
            test_contract(),
        )
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Applies the stale portion of a previously computed reconciliation plan atomically.
    pub(crate) fn apply_reconciliation(
        &mut self,
        plan: &ReconciliationPlan,
    ) -> Result<(), VisionGrepError> {
        if plan.stale_paths.is_empty() {
            return Ok(());
        }
        let transaction = self.conn.transaction()?;
        let mut changed = 0;
        {
            let mut stmt = transaction.prepare("DELETE FROM images WHERE path = ?1")?;
            for path in &plan.stale_paths {
                changed += stmt.execute([path.as_os_str().as_bytes()])?;
            }
        }
        if changed > 0 {
            bump_images_version(&transaction)?;
        }
        transaction.commit()?;
        Ok(())
    }

    pub(super) fn apply_updates(
        &mut self,
        updates: Vec<ImageUpdate>,
    ) -> Result<(), VisionGrepError> {
        if updates.is_empty() {
            return Ok(());
        }
        let transaction = self.conn.transaction()?;
        let mut changed = 0;
        {
            let mut upsert = transaction.prepare(
                "INSERT INTO images (path, mtime_ns, size, embedding)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(path) DO UPDATE SET
                   mtime_ns = excluded.mtime_ns,
                   size = excluded.size,
                   embedding = excluded.embedding",
            )?;
            let mut delete = transaction.prepare("DELETE FROM images WHERE path = ?1")?;
            for update in updates {
                changed += match update {
                    ImageUpdate::Upsert { file, embedding } => upsert.execute(params![
                        file.path_bytes(),
                        file.mtime_ns,
                        file.size,
                        embedding.to_le_bytes(),
                    ])?,
                    ImageUpdate::Delete { relative_path } => {
                        delete.execute([relative_path.as_os_str().as_bytes()])?
                    }
                };
            }
        }
        if changed > 0 {
            bump_images_version(&transaction)?;
        }
        transaction.commit()?;
        Ok(())
    }

    pub(crate) fn image_count(&self) -> Result<usize, VisionGrepError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM images", [], |row| row.get(0))?;
        usize::try_from(count).map_err(|source| VisionGrepError::NumericConversion {
            context: "counting indexed images",
            source,
        })
    }

    pub(crate) fn load_snapshot(
        &self,
        display_root: &Path,
    ) -> Result<IndexSnapshot, VisionGrepError> {
        IndexSnapshot::load(&self.conn, display_root)
    }

    pub(crate) fn images_version(&self) -> Result<[u8; 16], VisionGrepError> {
        self.conn
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                [IMAGES_VERSION_METADATA_KEY],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| VisionGrepError::IndexMetadataMissing {
                path: self.path.clone(),
                key: IMAGES_VERSION_METADATA_KEY,
            })
    }

    /// Looks up a query by exact text; case and whitespace differences are distinct cache keys.
    pub(crate) fn query_embedding(
        &self,
        query: &str,
    ) -> Result<Option<NormalizedEmbedding>, VisionGrepError> {
        let bytes = self
            .conn
            .query_row(
                "SELECT embedding FROM queries WHERE query = ?1",
                [query],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()?;

        bytes
            .map(|bytes| {
                NormalizedEmbedding::from_le_bytes(&bytes)
                    .map_err(|source| VisionGrepError::InvalidCachedQueryEmbedding { source })
            })
            .transpose()
    }

    pub(crate) fn upsert_query_embedding(
        &mut self,
        query: &str,
        embedding: &NormalizedEmbedding,
    ) -> Result<(), VisionGrepError> {
        self.conn.execute(
            "INSERT INTO queries (query, embedding)
             VALUES (?1, ?2)
             ON CONFLICT(query) DO UPDATE SET embedding = excluded.embedding",
            params![query, embedding.to_le_bytes()],
        )?;
        Ok(())
    }

    fn from_connection(
        conn: Connection,
        path: PathBuf,
        search_root: &Path,
        contract: EmbeddingContract,
    ) -> Result<Self, VisionGrepError> {
        conn.busy_timeout(SQLITE_BUSY_TIMEOUT)?;
        let mut index = Self {
            conn,
            path,
            lock: None,
        };
        index.init(search_root, contract)?;
        Ok(index)
    }

    /// Initializes the persisted embedding contract transactionally.
    ///
    /// An index from any older schema version is rebuilt from scratch. Contract changes clear
    /// only the affected vector family, while a wrong-root reuse is rejected before mutation.
    fn init(
        &mut self,
        search_root: &Path,
        contract: EmbeddingContract,
    ) -> Result<(), VisionGrepError> {
        let version = self
            .conn
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))?;
        if version > EMBEDDING_CACHE_VERSION {
            return Err(VisionGrepError::IndexVersionTooNew {
                found: version,
                supported: EMBEDDING_CACHE_VERSION,
            });
        }

        if version == EMBEDDING_CACHE_VERSION {
            let stored_root = self.required_metadata(ROOT_METADATA_KEY)?;
            let stored_root = PathBuf::from(OsString::from_vec(stored_root));
            if stored_root != search_root {
                return Err(VisionGrepError::IndexRootMismatch {
                    index: self.path.clone(),
                    expected: search_root.to_owned(),
                    found: stored_root,
                });
            }
        }

        let index_path = self.path.clone();
        let transaction = self.conn.transaction()?;
        if version < EMBEDDING_CACHE_VERSION {
            transaction.execute_batch(
                "DROP TABLE IF EXISTS images;
                 DROP TABLE IF EXISTS queries;
                 DROP TABLE IF EXISTS metadata;
                 CREATE TABLE images (
                    path       BLOB PRIMARY KEY,
                    mtime_ns   INTEGER NOT NULL,
                    size       INTEGER NOT NULL,
                    embedding  BLOB NOT NULL CHECK(length(embedding) = 2048)
                 );
                 CREATE TABLE queries (
                    query      TEXT PRIMARY KEY,
                    embedding  BLOB NOT NULL CHECK(length(embedding) = 2048)
                 );
                 CREATE TABLE metadata (
                    key        TEXT PRIMARY KEY,
                    value      BLOB NOT NULL
                 );",
            )?;
            bump_images_version(&transaction)?;
            transaction.pragma_update(None, "user_version", EMBEDDING_CACHE_VERSION)?;
            set_metadata(
                &transaction,
                ROOT_METADATA_KEY,
                search_root.as_os_str().as_bytes(),
            )?;
            set_metadata(
                &transaction,
                IMAGE_CONTRACT_METADATA_KEY,
                contract.image.as_bytes(),
            )?;
            set_metadata(
                &transaction,
                QUERY_CONTRACT_METADATA_KEY,
                contract.query.as_bytes(),
            )?;
        } else {
            let stored_image_contract = required_transaction_metadata(
                &transaction,
                &index_path,
                IMAGE_CONTRACT_METADATA_KEY,
            )?;
            if stored_image_contract != contract.image.as_bytes() {
                transaction.execute("DELETE FROM images", [])?;
                bump_images_version(&transaction)?;
                set_metadata(
                    &transaction,
                    IMAGE_CONTRACT_METADATA_KEY,
                    contract.image.as_bytes(),
                )?;
            }

            let stored_query_contract = required_transaction_metadata(
                &transaction,
                &index_path,
                QUERY_CONTRACT_METADATA_KEY,
            )?;
            if stored_query_contract != contract.query.as_bytes() {
                transaction.execute("DELETE FROM queries", [])?;
                set_metadata(
                    &transaction,
                    QUERY_CONTRACT_METADATA_KEY,
                    contract.query.as_bytes(),
                )?;
            }
        }
        transaction.commit()?;
        Ok(())
    }

    fn required_metadata(&self, key: &'static str) -> Result<Vec<u8>, VisionGrepError> {
        self.conn
            .query_row("SELECT value FROM metadata WHERE key = ?1", [key], |row| {
                row.get(0)
            })
            .optional()?
            .ok_or_else(|| VisionGrepError::IndexMetadataMissing {
                path: self.path.clone(),
                key,
            })
    }

    /// Closes the active database while retaining its lock through staging and installation.
    pub(crate) fn stage(
        self,
        search_root: &Path,
        contract: EmbeddingContract,
    ) -> Result<StagedImageIndex, VisionGrepError> {
        let Self { conn, path, lock } = self;
        conn.close()
            .map_err(|(_, source)| VisionGrepError::Index(source))?;
        StagedImageIndex::create(path, lock, search_root, contract)
    }
}

fn bump_images_version(transaction: &rusqlite::Transaction<'_>) -> Result<(), rusqlite::Error> {
    transaction.execute(
        "INSERT INTO metadata (key, value) VALUES (?1, randomblob(16))
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [IMAGES_VERSION_METADATA_KEY],
    )?;
    Ok(())
}

fn set_metadata(
    transaction: &rusqlite::Transaction<'_>,
    key: &str,
    value: &[u8],
) -> Result<(), rusqlite::Error> {
    transaction.execute(
        "INSERT INTO metadata (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

fn required_transaction_metadata(
    transaction: &rusqlite::Transaction<'_>,
    index_path: &Path,
    key: &'static str,
) -> Result<Vec<u8>, VisionGrepError> {
    transaction
        .query_row("SELECT value FROM metadata WHERE key = ?1", [key], |row| {
            row.get(0)
        })
        .optional()?
        .ok_or_else(|| VisionGrepError::IndexMetadataMissing {
            path: index_path.to_owned(),
            key,
        })
}

impl StagedImageIndex {
    fn create(
        destination: PathBuf,
        lock: Option<IndexLock>,
        search_root: &Path,
        contract: EmbeddingContract,
    ) -> Result<Self, VisionGrepError> {
        let parent =
            destination
                .parent()
                .ok_or_else(|| VisionGrepError::IndexPathWithoutFileName {
                    path: destination.clone(),
                })?;
        let temporary = TempFileBuilder::new()
            .prefix(REINDEX_FILE_PREFIX)
            .tempfile_in(parent)
            .map_err(|source| VisionGrepError::IndexFile {
                operation: "creating staged reindex",
                path: parent.to_owned(),
                source,
            })?;
        let conn = Connection::open(temporary.path())?;
        let index =
            ImageIndex::from_connection(conn, temporary.path().to_owned(), search_root, contract)?;

        Ok(Self {
            index,
            temporary,
            destination,
            _lock: lock,
        })
    }

    pub(crate) fn index_mut(&mut self) -> &mut ImageIndex {
        &mut self.index
    }

    /// Verifies the completed database before making it visible at the active index path.
    pub(crate) fn install(self) -> Result<(), VisionGrepError> {
        let Self {
            index,
            temporary,
            destination,
            _lock,
        } = self;
        let check = index
            .conn
            .query_row("PRAGMA quick_check(1)", [], |row| row.get::<_, String>(0))?;
        if check != "ok" {
            return Err(VisionGrepError::IndexIntegrity {
                path: temporary.path().to_owned(),
                detail: check,
            });
        }

        // Reading through the typed API also validates every persisted embedding blob.
        index.load_snapshot(Path::new(""))?;
        index
            .conn
            .close()
            .map_err(|(_, source)| VisionGrepError::Index(source))?;
        temporary
            .as_file()
            .sync_all()
            .map_err(|source| VisionGrepError::IndexFile {
                operation: "syncing staged reindex",
                path: temporary.path().to_owned(),
                source,
            })?;
        temporary
            .persist(&destination)
            .map_err(|error| VisionGrepError::IndexFile {
                operation: "installing staged reindex",
                path: destination.clone(),
                source: error.error,
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    use super::*;

    fn disabled_timing() -> TimingRecorder {
        TimingRecorder::disabled(crate::model::timing_metadata())
    }

    #[test]
    fn busy_index_notifies_before_waiting_and_opens_after_release() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let location = local_location(root);
        let first = ImageIndex::open(
            &location,
            root,
            test_contract(),
            || {
                panic!("an uncontended lock should not notify");
            },
            &mut disabled_timing(),
        )
        .unwrap();
        let (notify, waiting) = mpsc::channel();
        let (opened, finished) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                let index = ImageIndex::open(
                    &location,
                    root,
                    test_contract(),
                    move || {
                        notify.send(()).unwrap();
                    },
                    &mut disabled_timing(),
                )
                .unwrap();
                opened.send(index.image_count().unwrap()).unwrap();
            });
            let notified = waiting.recv_timeout(Duration::from_secs(5));
            let before_release = finished.try_recv();
            drop(first);
            assert_eq!(notified, Ok(()));
            assert_eq!(before_release, Err(mpsc::TryRecvError::Empty));
            assert_eq!(finished.recv().unwrap(), 0);
        });
    }

    #[test]
    fn index_lock_survives_staging_and_serializes_another_open() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let staged = create_staged_index(root);
        let (attempting, started) = mpsc::channel();
        let (acquired, finished) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                attempting.send(()).unwrap();
                let index = open_disk_index(root);
                acquired.send(index.image_count().unwrap()).unwrap();
            });
            started.recv().unwrap();
            let blocked = finished.recv_timeout(Duration::from_millis(50));
            staged.install().unwrap();
            assert_eq!(blocked, Err(mpsc::RecvTimeoutError::Timeout));
            assert_eq!(finished.recv().unwrap(), 0);
        });
        assert_eq!(
            fs::metadata(root.join(".visiongrep.db.lock"))
                .unwrap()
                .len(),
            0
        );
    }

    fn local_location(root: &Path) -> IndexLocation {
        IndexLocation::resolve(root, None).unwrap()
    }

    fn open_disk_index(root: &Path) -> ImageIndex {
        ImageIndex::open(
            &local_location(root),
            root,
            test_contract(),
            || {},
            &mut disabled_timing(),
        )
        .unwrap()
    }

    fn create_staged_index(root: &Path) -> StagedImageIndex {
        open_disk_index(root).stage(root, test_contract()).unwrap()
    }

    fn embedding() -> NormalizedEmbedding {
        let mut values = vec![0.0; crate::embedding::EMBEDDING_DIM];
        values[0] = 0.6;
        values[1] = 0.8;
        NormalizedEmbedding::from_model_output(values).unwrap()
    }

    fn image_file(path: PathBuf) -> ImageFile {
        ImageFile {
            relative_path: path,
            mtime_ns: 10,
            size: 20,
        }
    }

    fn insert(index: &mut ImageIndex, file: &ImageFile) {
        index
            .apply_updates(vec![ImageUpdate::Upsert {
                file: file.clone(),
                embedding: embedding(),
            }])
            .unwrap();
    }

    fn populate_reconciliation_benchmark(index: &mut ImageIndex, files: &[ImageFile]) {
        let transaction = index.conn.transaction().unwrap();
        let bytes = embedding().to_le_bytes();
        {
            let mut statement = transaction
                .prepare(
                    "INSERT INTO images (path, mtime_ns, size, embedding)
                     VALUES (?1, ?2, ?3, ?4)",
                )
                .unwrap();
            for file in files {
                statement
                    .execute(params![
                        file.relative_path.as_os_str().as_bytes(),
                        file.mtime_ns,
                        file.size,
                        &bytes,
                    ])
                    .unwrap();
            }
        }
        bump_images_version(&transaction).unwrap();
        transaction.commit().unwrap();
    }

    fn per_file_query_changed_count(index: &ImageIndex, files: &[ImageFile]) -> usize {
        let mut statement = index
            .conn
            .prepare("SELECT mtime_ns, size FROM images WHERE path = ?1")
            .unwrap();
        files
            .iter()
            .filter(|file| {
                let cached = statement
                    .query_row([file.relative_path.as_os_str().as_bytes()], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
                    })
                    .optional()
                    .unwrap();
                cached != Some((file.mtime_ns, file.size))
            })
            .count()
    }

    fn duration_summary(mut samples: Vec<f64>) -> serde_json::Value {
        samples.sort_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let p95 = samples[(samples.len() * 95).div_ceil(100) - 1];
        serde_json::json!({"samples": samples.len(), "median_ms": median, "p95_ms": p95})
    }

    #[test]
    fn embedding_round_trips_through_bytes() {
        let embedding = embedding();
        let bytes = embedding.to_le_bytes();

        assert_eq!(
            NormalizedEmbedding::from_le_bytes(&bytes).unwrap(),
            embedding
        );
    }

    #[test]
    fn custom_index_requires_a_file_name() {
        let root = tempfile::tempdir().unwrap();
        for custom_path in [Path::new(""), Path::new("/")] {
            assert!(matches!(
                IndexLocation::resolve(root.path(), Some(custom_path)),
                Err(VisionGrepError::IndexPathWithoutFileName { path }) if path == custom_path
            ));
        }
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[test]
    fn custom_index_rejects_an_existing_directory() {
        let root = tempfile::tempdir().unwrap();
        let custom_path = root.path().canonicalize().unwrap().join("index-directory");
        fs::create_dir(&custom_path).unwrap();
        assert!(matches!(
            IndexLocation::resolve(root.path(), Some(&custom_path)),
            Err(VisionGrepError::IndexPathIsDirectory { path }) if path == custom_path
        ));
        assert!(custom_path.is_dir());
        assert_eq!(fs::read_dir(&custom_path).unwrap().count(), 0);
    }

    #[test]
    fn index_locations_follow_symlinks_and_reject_lock_paths_and_hard_links() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        let real = root.join("real.db");
        let alias = root.join("alias.db");
        fs::write(&real, []).unwrap();
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        assert_eq!(
            IndexLocation::resolve(&root, Some(&alias)).unwrap().path(),
            real
        );
        assert!(IndexLocation::resolve(&root, Some(&root.join("real.db.lock"))).is_err());
        fs::hard_link(&real, root.join("hardlink.db")).unwrap();
        assert!(IndexLocation::resolve(&root, Some(&real)).is_err());
    }

    #[test]
    fn custom_index_rejects_a_missing_parent_without_creating_it() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("missing");
        let custom_path = parent.join("index.db");
        assert!(matches!(
            IndexLocation::resolve(root.path(), Some(&custom_path)),
            Err(VisionGrepError::IndexFile { path, source, .. })
                if path == parent && source.kind() == std::io::ErrorKind::NotFound
        ));
        assert!(!parent.exists());
    }

    #[test]
    fn opening_a_newer_schema_preserves_the_database() {
        let root = tempfile::tempdir().unwrap();
        let location = local_location(root.path());
        let mut index = open_disk_index(root.path());
        insert(&mut index, &image_file(PathBuf::from("image.png")));
        index
            .upsert_query_embedding("a picture", &embedding())
            .unwrap();
        let future_version = EMBEDDING_CACHE_VERSION + 1;
        index
            .conn
            .pragma_update(None, "user_version", future_version)
            .unwrap();
        drop(index);
        let original = fs::read(location.path()).unwrap();

        assert!(matches!(
            ImageIndex::open(&location, root.path(), test_contract(), || {}, &mut disabled_timing()),
            Err(VisionGrepError::IndexVersionTooNew { found, supported })
                if found == future_version && supported == EMBEDDING_CACHE_VERSION
        ));
        assert_eq!(fs::read(location.path()).unwrap(), original);
    }

    #[test]
    fn index_round_trips_embeddings() {
        let mut index = ImageIndex::in_memory().unwrap();
        let file = image_file(PathBuf::from("image.jpg"));

        insert(&mut index, &file);

        let snapshot = index.load_snapshot(Path::new("photos")).unwrap();
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot.relative_path(0), Path::new("image.jpg"));
        assert_eq!(snapshot.files()[0].mtime_ns, file.mtime_ns);
        assert_eq!(snapshot.files()[0].size, file.size);
        assert_eq!(snapshot.embedding(0), embedding().as_array());
        assert!(snapshot.plan_reconciliation(&[file]).is_empty());
    }

    #[test]
    fn images_version_changes_only_for_image_writes() {
        let directory = tempfile::tempdir().unwrap();
        let mut index = open_disk_index(directory.path());
        let initial = index.images_version().unwrap();
        let image = image_file(PathBuf::from("image.jpg"));
        insert(&mut index, &image);
        let inserted = index.images_version().unwrap();
        assert_ne!(inserted, initial);

        let updated = ImageFile {
            mtime_ns: image.mtime_ns + 1,
            ..image
        };
        insert(&mut index, &updated);
        let upserted = index.images_version().unwrap();
        assert_ne!(upserted, inserted);
        drop(index);

        let mut index = open_disk_index(directory.path());
        assert_eq!(index.images_version().unwrap(), upserted);
        index.upsert_query_embedding("query", &embedding()).unwrap();
        assert_eq!(index.images_version().unwrap(), upserted);
        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let unchanged = snapshot.plan_reconciliation(&[updated]);
        assert!(unchanged.is_empty());
        index.apply_reconciliation(&unchanged).unwrap();
        assert_eq!(index.images_version().unwrap(), upserted);
        let stale = snapshot.plan_reconciliation(&[]);
        index.apply_reconciliation(&stale).unwrap();
        let reconciled = index.images_version().unwrap();
        assert_ne!(reconciled, upserted);
        index.apply_reconciliation(&stale).unwrap();
        assert_eq!(index.images_version().unwrap(), reconciled);
        index
            .apply_updates(vec![ImageUpdate::Delete {
                relative_path: PathBuf::from("missing.jpg"),
            }])
            .unwrap();
        assert_eq!(index.images_version().unwrap(), reconciled);

        let image = image_file(PathBuf::from("invalid.jpg"));
        insert(&mut index, &image);
        let before_delete = index.images_version().unwrap();
        index
            .apply_updates(vec![ImageUpdate::Delete {
                relative_path: image.relative_path,
            }])
            .unwrap();
        assert_ne!(index.images_version().unwrap(), before_delete);
    }

    #[test]
    fn removes_entries_for_renamed_or_deleted_images() {
        let mut index = ImageIndex::in_memory().unwrap();
        let old_file = image_file(PathBuf::from("old-name.jpg"));
        let renamed_file = image_file(PathBuf::from("new-name.jpg"));

        insert(&mut index, &old_file);
        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let plan = snapshot.plan_reconciliation(std::slice::from_ref(&renamed_file));
        index.apply_reconciliation(&plan).unwrap();

        assert!(index.load_snapshot(Path::new("")).unwrap().is_empty());
        assert_eq!(plan.missing().len(), 1);
    }

    #[test]
    fn plan_without_deletions_keeps_new_and_changed_files() {
        let mut index = ImageIndex::in_memory().unwrap();
        let mut changed = image_file("b.jpg".into());
        insert(&mut index, &image_file("a.jpg".into()));
        insert(&mut index, &changed);
        changed.size += 1;
        let files = [changed, image_file("c.jpg".into())];
        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let plan = snapshot.plan_reconciliation(&files);
        assert_eq!(plan.stale_paths, [Path::new("a.jpg")]);
        let plan = plan.without_deletions();
        assert!(plan.stale_paths.is_empty());
        assert_eq!(
            plan.missing()
                .iter()
                .map(ImageFile::path_bytes)
                .collect::<Vec<_>>(),
            [b"b.jpg", b"c.jpg"]
        );
    }

    #[test]
    fn subset_preserves_list_order_and_skips_files_without_rows() {
        let mut snapshot = IndexSnapshot::default();
        for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"] {
            snapshot.push(image_file(name.into()), &embedding());
        }
        let files = ["d.jpg", "a.jpg", "e.jpg"].map(|name| image_file(name.into()));
        let subset = snapshot.subset(&files);
        assert_eq!(subset.len(), 2);
        assert_eq!(subset.relative_path(0), Path::new("d.jpg"));
        assert_eq!(subset.relative_path(1), Path::new("a.jpg"));
    }

    #[test]
    fn bulk_reconciliation_preserves_unchanged_and_detects_metadata_changes() {
        let mut index = ImageIndex::in_memory().unwrap();
        let unchanged = image_file(PathBuf::from("a.jpg"));
        let changed = image_file(PathBuf::from("b.jpg"));
        insert(&mut index, &unchanged);
        insert(&mut index, &changed);
        let changed = ImageFile {
            relative_path: changed.relative_path,
            mtime_ns: changed.mtime_ns + 1,
            size: changed.size,
        };

        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let plan = snapshot.plan_reconciliation(&[unchanged, changed.clone()]);

        assert_eq!(plan.missing().len(), 1);
        assert_eq!(plan.missing()[0].relative_path, changed.relative_path);
        index.apply_reconciliation(&plan).unwrap();
        assert_eq!(index.load_snapshot(Path::new("")).unwrap().len(), 2);
    }

    #[test]
    fn reconciliation_preserves_unchanged_discovered_paths_with_shared_prefixes() {
        use crate::index::scan::{SearchRoot, discover_images};

        let directory = tempfile::tempdir().unwrap();
        fs::create_dir(directory.path().join("a")).unwrap();
        for path in ["a/x.jpg", "a.jpg"] {
            fs::write(directory.path().join(path), []).unwrap();
        }
        let root = SearchRoot::resolve(directory.path()).unwrap();
        let mut index = ImageIndex::in_memory().unwrap();
        for file in discover_images(&root).unwrap() {
            insert(&mut index, &file);
        }

        let files = discover_images(&root).unwrap();
        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let plan = snapshot.plan_reconciliation(&files);

        assert!(plan.missing().is_empty());
        assert!(plan.stale_paths.is_empty());
        index.apply_reconciliation(&plan).unwrap();
        let records = index.load_snapshot(Path::new("")).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records.relative_path(0), Path::new("a.jpg"));
        assert_eq!(records.relative_path(1), Path::new("a/x.jpg"));
        assert!((0..records.len()).all(|row| records.embedding(row) == embedding().as_array()));
    }

    #[test]
    fn bulk_reconciliation_handles_discovered_paths_before_and_after_cached_paths() {
        let mut index = ImageIndex::in_memory().unwrap();
        let cached = image_file(PathBuf::from("middle.jpg"));
        insert(&mut index, &cached);
        let first = image_file(PathBuf::from("first.jpg"));
        let last = image_file(PathBuf::from("z-last.jpg"));

        let snapshot = index.load_snapshot(Path::new("")).unwrap();
        let plan = snapshot.plan_reconciliation(&[first.clone(), cached, last.clone()]);

        assert_eq!(plan.missing().len(), 2);
        assert_eq!(plan.missing()[0].relative_path, first.relative_path);
        assert_eq!(plan.missing()[1].relative_path, last.relative_path);
    }

    #[test]
    #[ignore = "release benchmark for bulk index reconciliation"]
    fn reconciliation_performance_matrix() {
        let mut results = Vec::new();
        for corpus_size in [10_000, 100_000] {
            let files = (0..corpus_size)
                .map(|number| image_file(PathBuf::from(format!("image-{number:06}.jpg"))))
                .collect::<Vec<_>>();
            let mut changed = files.clone();
            for file in changed.iter_mut().step_by(100) {
                file.mtime_ns += 1;
            }

            let mut index = ImageIndex::in_memory().unwrap();
            populate_reconciliation_benchmark(&mut index, &files);
            let snapshot = index.load_snapshot(Path::new("")).unwrap();
            for (scenario, discovered, expected_changed) in [
                ("unchanged", &files, 0),
                ("one_percent_changed", &changed, corpus_size / 100),
            ] {
                let mut per_file_samples = Vec::new();
                let mut bulk_samples = Vec::new();
                for _ in 0..21 {
                    let started = Instant::now();
                    let actual = per_file_query_changed_count(&index, discovered);
                    per_file_samples.push(started.elapsed().as_secs_f64() * 1_000.0);
                    assert_eq!(actual, expected_changed);

                    let started = Instant::now();
                    let plan = snapshot.plan_reconciliation(discovered);
                    bulk_samples.push(started.elapsed().as_secs_f64() * 1_000.0);
                    assert_eq!(plan.missing().len(), expected_changed);
                    assert!(plan.stale_paths.is_empty());
                }
                results.push(serde_json::json!({
                    "corpus_size": corpus_size,
                    "scenario": scenario,
                    "per_file_queries": duration_summary(per_file_samples),
                    "ordered_bulk_pass": duration_summary(bulk_samples),
                }));
            }
        }
        println!("{}", serde_json::to_string(&results).unwrap());
    }

    #[test]
    fn image_and_query_contracts_are_invalidated_independently() {
        let directory = tempfile::tempdir().unwrap();
        let location = local_location(directory.path());
        let file = image_file(PathBuf::from("image.jpg"));
        let query_embedding = embedding();
        let original_version = {
            let mut index = ImageIndex::open(
                &location,
                directory.path(),
                test_contract(),
                || {},
                &mut disabled_timing(),
            )
            .unwrap();
            insert(&mut index, &file);
            index
                .upsert_query_embedding("cached query", &query_embedding)
                .unwrap();
            index.images_version().unwrap()
        };

        let image_changed = EmbeddingContract {
            image: "changed-image-contract",
            query: test_contract().query,
        };
        let restored_version = {
            let mut index = ImageIndex::open(
                &location,
                directory.path(),
                image_changed,
                || {},
                &mut disabled_timing(),
            )
            .unwrap();
            assert!(index.load_snapshot(Path::new("")).unwrap().is_empty());
            assert_ne!(index.images_version().unwrap(), original_version);
            assert_eq!(
                index.query_embedding("cached query").unwrap(),
                Some(query_embedding.clone())
            );
            insert(&mut index, &file);
            index.images_version().unwrap()
        };

        let query_changed = EmbeddingContract {
            image: image_changed.image,
            query: "changed-query-contract",
        };
        let index = ImageIndex::open(
            &location,
            directory.path(),
            query_changed,
            || {},
            &mut disabled_timing(),
        )
        .unwrap();
        assert_eq!(index.load_snapshot(Path::new("")).unwrap().len(), 1);
        assert_eq!(index.images_version().unwrap(), restored_version);
        assert!(index.query_embedding("cached query").unwrap().is_none());
    }

    #[test]
    fn custom_index_rejects_reuse_for_another_search_root() {
        let directory = tempfile::tempdir().unwrap();
        let first_root = directory.path().join("first");
        let second_root = directory.path().join("second");
        fs::create_dir(&first_root).unwrap();
        fs::create_dir(&second_root).unwrap();
        let index_path = directory.path().join("shared.db");
        let location = IndexLocation::resolve(&first_root, Some(&index_path)).unwrap();
        drop(
            ImageIndex::open(
                &location,
                &first_root,
                test_contract(),
                || {},
                &mut disabled_timing(),
            )
            .unwrap(),
        );

        let error = match ImageIndex::open(
            &location,
            &second_root,
            test_contract(),
            || {},
            &mut disabled_timing(),
        ) {
            Ok(_) => panic!("wrong-root index reuse unexpectedly succeeded"),
            Err(error) => error,
        };

        assert!(matches!(error, VisionGrepError::IndexRootMismatch { .. }));
    }

    #[test]
    fn custom_index_does_not_write_inside_search_root() {
        let root = tempfile::tempdir().unwrap();
        let index_directory = tempfile::tempdir().unwrap();
        let index_path = index_directory.path().join("external.db");
        let location = IndexLocation::resolve(root.path(), Some(&index_path)).unwrap();

        drop(
            ImageIndex::open(
                &location,
                root.path(),
                test_contract(),
                || {},
                &mut disabled_timing(),
            )
            .unwrap(),
        );

        assert!(index_path.exists());
        assert!(!root.path().join(INDEX_FILE_NAME).exists());
    }

    #[test]
    fn relative_custom_index_is_resolved_from_working_directory() {
        let root = tempfile::tempdir().unwrap();
        let working_directory = std::env::current_dir().unwrap().canonicalize().unwrap();

        let location = IndexLocation::resolve(root.path(), Some(Path::new("relative.db"))).unwrap();

        assert_eq!(location.path(), working_directory.join("relative.db"));
    }

    #[test]
    fn staged_custom_index_lives_beside_its_destination() {
        let root = tempfile::tempdir().unwrap();
        let index_directory = tempfile::tempdir().unwrap();
        let location =
            IndexLocation::resolve(root.path(), Some(&index_directory.path().join("index.db")))
                .unwrap();
        let staged = ImageIndex::open(
            &location,
            root.path(),
            test_contract(),
            || {},
            &mut disabled_timing(),
        )
        .unwrap()
        .stage(root.path(), test_contract())
        .unwrap();
        let expected_parent = index_directory.path().canonicalize().unwrap();

        assert_eq!(
            staged.temporary.path().parent(),
            Some(expected_parent.as_path())
        );
        staged.install().unwrap();
        assert!(location.path().exists());
    }

    #[test]
    fn query_embeddings_round_trip() {
        let mut index = ImageIndex::in_memory().unwrap();

        assert!(index.query_embedding("cable drums").unwrap().is_none());
        let embedding = embedding();
        index
            .upsert_query_embedding("cable drums", &embedding)
            .unwrap();

        assert_eq!(
            index.query_embedding("cable drums").unwrap(),
            Some(embedding)
        );
    }

    #[test]
    fn incompatible_cache_version_clears_embeddings() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE images (
                path TEXT PRIMARY KEY,
                mtime INTEGER NOT NULL,
                size INTEGER NOT NULL,
                embedding BLOB NOT NULL
             );
             INSERT INTO images VALUES ('old.jpg', 10, 20, X'00000000');",
        )
        .unwrap();

        let index = ImageIndex::from_connection(
            conn,
            PathBuf::from("<memory>"),
            Path::new("/test-root"),
            test_contract(),
        )
        .unwrap();

        assert!(index.load_snapshot(Path::new("")).unwrap().is_empty());
        let version = index
            .conn
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap();
        assert_eq!(version, EMBEDDING_CACHE_VERSION);
    }

    #[test]
    fn previous_schema_version_is_rebuilt() {
        let directory = tempfile::tempdir().unwrap();
        let location = local_location(directory.path());
        let conn = Connection::open(location.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE images (
                path BLOB PRIMARY KEY,
                mtime_ns INTEGER NOT NULL,
                size INTEGER NOT NULL,
                embedding BLOB NOT NULL CHECK(length(embedding) = 2048)
             );
             CREATE TABLE queries (
                query TEXT PRIMARY KEY,
                embedding BLOB NOT NULL CHECK(length(embedding) = 2048)
             );
             PRAGMA user_version = 3;",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO images (path, mtime_ns, size, embedding) VALUES (?1, 10, 20, ?2)",
            params![b"image.jpg", embedding().to_le_bytes()],
        )
        .unwrap();
        drop(conn);

        let index = ImageIndex::open(
            &location,
            directory.path(),
            test_contract(),
            || {},
            &mut disabled_timing(),
        )
        .unwrap();

        assert!(index.load_snapshot(Path::new("")).unwrap().is_empty());
        assert_eq!(
            index
                .conn
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            EMBEDDING_CACHE_VERSION
        );
    }

    #[test]
    fn current_schema_without_root_metadata_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let location = local_location(directory.path());
        let conn = Connection::open(location.path()).unwrap();
        conn.execute_batch("CREATE TABLE metadata (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
            .unwrap();
        conn.pragma_update(None, "user_version", EMBEDDING_CACHE_VERSION)
            .unwrap();
        drop(conn);

        let error = match ImageIndex::open(
            &location,
            directory.path(),
            test_contract(),
            || {},
            &mut disabled_timing(),
        ) {
            Ok(_) => panic!("index without root metadata unexpectedly opened"),
            Err(error) => error,
        };

        assert!(matches!(
            error,
            VisionGrepError::IndexMetadataMissing { .. }
        ));
    }

    #[test]
    fn index_preserves_non_utf8_paths() {
        let mut index = ImageIndex::in_memory().unwrap();
        let path = PathBuf::from(OsString::from_vec(vec![
            b'i', b'm', b'g', 0xff, b'.', b'j', b'p', b'g',
        ]));
        let file = image_file(path.clone());

        insert(&mut index, &file);

        assert_eq!(
            index.load_snapshot(Path::new("")).unwrap().relative_path(0),
            path
        );
    }

    #[test]
    fn invalid_cached_embedding_is_rejected() {
        let mut index = ImageIndex::in_memory().unwrap();
        let transaction = index.conn.transaction().unwrap();
        transaction
            .execute(
                "INSERT INTO images (path, mtime_ns, size, embedding) VALUES (?1, 10, 20, ?2)",
                params![b"bad.jpg", vec![0_u8; 2048]],
            )
            .unwrap();
        bump_images_version(&transaction).unwrap();
        transaction.commit().unwrap();

        let error = index.load_snapshot(Path::new("photos")).unwrap_err();

        assert!(matches!(
            error,
            VisionGrepError::InvalidCachedImageEmbedding { path, .. }
                if path == Path::new("photos/bad.jpg")
        ));
    }

    #[test]
    fn update_batch_is_atomic() {
        let mut index = ImageIndex::in_memory().unwrap();
        index
            .conn
            .execute_batch(
                "CREATE TRIGGER reject_bad_image
                 BEFORE INSERT ON images
                 WHEN NEW.path = X'6261642E6A7067'
                 BEGIN
                   SELECT RAISE(ABORT, 'rejected test image');
                 END;",
            )
            .unwrap();
        let good = image_file(PathBuf::from("good.jpg"));
        let bad = image_file(PathBuf::from("bad.jpg"));
        let version = index.images_version().unwrap();

        assert!(
            index
                .apply_updates(vec![
                    ImageUpdate::Upsert {
                        file: good,
                        embedding: embedding(),
                    },
                    ImageUpdate::Upsert {
                        file: bad,
                        embedding: embedding(),
                    },
                ])
                .is_err()
        );
        assert!(index.load_snapshot(Path::new("")).unwrap().is_empty());
        assert_eq!(index.images_version().unwrap(), version);
    }

    #[test]
    fn failed_staged_reindex_preserves_the_complete_active_index() {
        let directory = tempfile::tempdir().unwrap();
        let original_file = image_file(PathBuf::from("original.jpg"));
        let original_query = embedding();
        {
            let mut original = open_disk_index(directory.path());
            insert(&mut original, &original_file);
            original
                .upsert_query_embedding("cached query", &original_query)
                .unwrap();
        }

        let mut staged = create_staged_index(directory.path());
        let first_batch = (0..super::super::ingest::INDEX_BATCH_SIZE)
            .map(|number| ImageUpdate::Upsert {
                file: image_file(PathBuf::from(format!("staged-{number}.jpg"))),
                embedding: embedding(),
            })
            .collect();
        staged.index_mut().apply_updates(first_batch).unwrap();

        staged
            .index_mut()
            .conn
            .execute_batch(
                "CREATE TRIGGER reject_later_batch
                 BEFORE INSERT ON images
                 WHEN NEW.path = X'6661696C2E6A7067'
                 BEGIN
                   SELECT RAISE(ABORT, 'injected later-batch failure');
                 END;",
            )
            .unwrap();
        let later_batch = vec![ImageUpdate::Upsert {
            file: image_file(PathBuf::from("fail.jpg")),
            embedding: embedding(),
        }];

        assert!(staged.index_mut().apply_updates(later_batch).is_err());
        drop(staged);

        let original = open_disk_index(directory.path());
        let records = original.load_snapshot(Path::new("")).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records.relative_path(0), original_file.relative_path);
        assert_eq!(
            original.query_embedding("cached query").unwrap(),
            Some(original_query)
        );
    }

    #[test]
    fn completed_staged_reindex_replaces_the_active_index() {
        let directory = tempfile::tempdir().unwrap();
        let old_file = image_file(PathBuf::from("old.jpg"));
        let old_version = {
            let mut original = open_disk_index(directory.path());
            insert(&mut original, &old_file);
            original.images_version().unwrap()
        };

        let new_file = image_file(PathBuf::from("new.jpg"));
        let mut staged = create_staged_index(directory.path());
        assert_ne!(staged.index_mut().images_version().unwrap(), old_version);
        insert(staged.index_mut(), &new_file);
        let staged_version = staged.index_mut().images_version().unwrap();
        staged.install().unwrap();
        let installed = open_disk_index(directory.path());

        let records = installed.load_snapshot(Path::new("")).unwrap();
        assert_eq!(installed.images_version().unwrap(), staged_version);
        assert_eq!(records.len(), 1);
        assert_eq!(records.relative_path(0), new_file.relative_path);
    }
}
