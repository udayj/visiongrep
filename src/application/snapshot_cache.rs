use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::index::IndexSnapshot;

const SNAPSHOT_CACHE_BYTES: usize = 512 * 1024 * 1024;

pub(crate) struct SnapshotCache {
    state: Mutex<CacheState>,
    budget: usize,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<PathBuf, CachedSnapshot>,
    tick: u64,
}

struct CachedSnapshot {
    version: [u8; 16],
    snapshot: Arc<IndexSnapshot>,
    bytes: usize,
    last_used: u64,
}

impl SnapshotCache {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::default(),
            budget: SNAPSHOT_CACHE_BYTES,
        }
    }

    pub(super) fn get(&self, path: &Path, version: [u8; 16]) -> Option<Arc<IndexSnapshot>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.tick += 1;
        let tick = state.tick;
        let entry = state.entries.get_mut(path)?;
        if entry.version != version {
            return None;
        }
        entry.last_used = tick;
        Some(Arc::clone(&entry.snapshot))
    }

    pub(super) fn insert(&self, path: &Path, version: [u8; 16], snapshot: &Arc<IndexSnapshot>) {
        let bytes = snapshot.byte_size();
        // Release evicted snapshots after unlocking, even if the cache held their last reference.
        let mut evicted = Vec::new();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if bytes > self.budget {
            evicted.extend(state.entries.remove(path));
            return;
        }

        state.tick += 1;
        let last_used = state.tick;
        evicted.extend(state.entries.insert(
            path.to_owned(),
            CachedSnapshot {
                version,
                snapshot: Arc::clone(snapshot),
                bytes,
                last_used,
            },
        ));
        let mut total: usize = state.entries.values().map(|entry| entry.bytes).sum();
        while total > self.budget {
            let Some(path) = state
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(path, _)| path.clone())
            else {
                break;
            };
            if let Some(entry) = state.entries.remove(&path) {
                total -= entry.bytes;
                evicted.push(entry);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::{EMBEDDING_DIM, NormalizedEmbedding};

    fn snapshot(path: &str) -> Arc<IndexSnapshot> {
        let mut values = vec![0.0; EMBEDDING_DIM];
        values[0] = 1.0;
        Arc::new(IndexSnapshot::from_test_images(vec![(
            PathBuf::from(path),
            NormalizedEmbedding::from_model_output(values).unwrap(),
        )]))
    }

    #[test]
    fn cache_evicts_the_least_recently_used_snapshot() {
        let snapshot = snapshot("image.jpg");
        let cache = SnapshotCache {
            budget: 2 * snapshot.byte_size(),
            ..SnapshotCache::new()
        };
        let (first, second, third) = (Path::new("a.db"), Path::new("b.db"), Path::new("c.db"));
        let version = [1; 16];
        cache.insert(first, version, &snapshot);
        cache.insert(second, version, &snapshot);
        assert!(Arc::ptr_eq(&cache.get(first, version).unwrap(), &snapshot));

        cache.insert(third, version, &snapshot);

        assert!(cache.get(second, version).is_none());
        assert!(cache.get(first, version).is_some());
        assert!(cache.get(third, version).is_some());
    }

    #[test]
    fn an_over_budget_snapshot_is_available_only_to_the_request() {
        let small = snapshot("a.jpg");
        let large = snapshot("longer-name.jpg");
        let cache = SnapshotCache {
            budget: small.byte_size(),
            ..SnapshotCache::new()
        };
        let index = Path::new("photos.db");
        cache.insert(index, [1; 16], &small);

        cache.insert(index, [2; 16], &large);

        assert!(cache.get(index, [1; 16]).is_none());
        assert!(cache.get(index, [2; 16]).is_none());
        assert_eq!(large.relative_path(0), Path::new("longer-name.jpg"));
    }
}
