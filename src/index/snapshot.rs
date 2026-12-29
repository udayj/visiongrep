use std::cmp::Ordering;
use std::ffi::OsString;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};

use rusqlite::Connection;

use crate::embedding::{EMBEDDING_DIM, NormalizedEmbedding, decode_normalized_embedding};
use crate::error::VisionGrepError;

use super::scan::ImageFile;

/// Indexed image metadata in native path byte order, with one normalized vector per row.
#[derive(Debug, Default)]
pub(crate) struct IndexSnapshot {
    files: Vec<ImageFile>,
    embeddings: Vec<f32>,
}

impl IndexSnapshot {
    pub(super) fn load(conn: &Connection, display_root: &Path) -> Result<Self, VisionGrepError> {
        let mut statement =
            conn.prepare("SELECT path, mtime_ns, size, embedding FROM images ORDER BY path")?;
        let mut rows = statement.query([])?;
        let mut snapshot = Self::default();
        while let Some(row) = rows.next()? {
            let relative_path = PathBuf::from(OsString::from_vec(row.get(0)?));
            let value = row.get_ref(3)?;
            let bytes = value.as_blob().map_err(|_| {
                rusqlite::Error::InvalidColumnType(3, "embedding".to_owned(), value.data_type())
            })?;
            let embedding = decode_normalized_embedding(bytes).map_err(|source| {
                VisionGrepError::InvalidCachedImageEmbedding {
                    path: display_root.join(&relative_path),
                    source,
                }
            })?;
            snapshot.files.push(ImageFile {
                relative_path,
                mtime_ns: row.get(1)?,
                size: row.get(2)?,
            });
            snapshot.embeddings.extend_from_slice(&embedding);
        }
        Ok(snapshot)
    }

    /// Appends an embedded file in discovery order.
    pub(super) fn push(&mut self, file: ImageFile, embedding: &NormalizedEmbedding) {
        self.files.push(file);
        self.embeddings.extend_from_slice(embedding.as_array());
    }

    pub(crate) fn len(&self) -> usize {
        self.files.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub(crate) fn relative_path(&self, row: usize) -> &Path {
        &self.files[row].relative_path
    }

    pub(crate) fn embedding(&self, row: usize) -> &[f32; EMBEDDING_DIM] {
        &self.embeddings.as_chunks::<EMBEDDING_DIM>().0[row]
    }

    pub(crate) fn copy_embedding(&self, row: usize) -> NormalizedEmbedding {
        NormalizedEmbedding::from_validated_array(*self.embedding(row))
    }

    pub(crate) fn find(&self, relative_path: &Path) -> Option<usize> {
        let path = relative_path.as_os_str().as_bytes();
        self.files
            .binary_search_by(|file| file.path_bytes().cmp(path))
            .ok()
    }

    /// Selects the rows of `files`, in their order, skipping files with no row.
    pub(crate) fn subset(&self, files: &[ImageFile]) -> Self {
        let mut subset = Self::default();
        for file in files {
            if let Some(row) = self.find(&file.relative_path) {
                subset.push(file.clone(), &self.copy_embedding(row));
            }
        }
        subset
    }

    pub(crate) fn byte_size(&self) -> usize {
        size_of_val(self.embeddings.as_slice())
            + self
                .files
                .iter()
                .map(|file| file.path_bytes().len())
                .sum::<usize>()
    }

    /// Merges discovery and snapshot metadata in native path byte order. Nanosecond mtime and
    /// size are the change detector.
    pub(crate) fn plan_reconciliation(&self, mut files: &[ImageFile]) -> ReconciliationPlan {
        let mut cached = self.files.as_slice();
        let mut missing = Vec::new();
        let mut stale_paths = Vec::new();
        while let (Some((file, rest)), Some((cached_file, cached_rest))) =
            (files.split_first(), cached.split_first())
        {
            match file.path_bytes().cmp(cached_file.path_bytes()) {
                Ordering::Less => {
                    missing.push(file.clone());
                    files = rest;
                }
                Ordering::Equal => {
                    if (file.mtime_ns, file.size) != (cached_file.mtime_ns, cached_file.size) {
                        missing.push(file.clone());
                    }
                    files = rest;
                    cached = cached_rest;
                }
                Ordering::Greater => {
                    stale_paths.push(cached_file.relative_path.clone());
                    cached = cached_rest;
                }
            }
        }
        missing.extend_from_slice(files);
        stale_paths.extend(cached.iter().map(|file| file.relative_path.clone()));
        ReconciliationPlan {
            missing,
            stale_paths,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_images(mut images: Vec<(PathBuf, NormalizedEmbedding)>) -> Self {
        images.sort_by(|(left, _), (right, _)| {
            left.as_os_str()
                .as_bytes()
                .cmp(right.as_os_str().as_bytes())
        });
        let mut snapshot = Self::default();
        for (relative_path, embedding) in images {
            snapshot.push(
                ImageFile {
                    relative_path,
                    mtime_ns: 0,
                    size: 0,
                },
                &embedding,
            );
        }
        snapshot
    }

    #[cfg(test)]
    pub(super) fn files(&self) -> &[ImageFile] {
        &self.files
    }
}

pub(crate) struct ReconciliationPlan {
    missing: Vec<ImageFile>,
    pub(super) stale_paths: Vec<PathBuf>,
}

impl ReconciliationPlan {
    pub(crate) fn missing(&self) -> &[ImageFile] {
        &self.missing
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.missing.is_empty() && self.stale_paths.is_empty()
    }

    /// Keeps rows that are absent from a file list, which covers only part of the root.
    pub(crate) fn without_deletions(self) -> Self {
        Self {
            stale_paths: Vec::new(),
            ..self
        }
    }
}
