use std::fs::{File, OpenOptions};
use std::path::Path;

use sha2::{Digest, Sha256};

pub(super) fn key(components: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for component in components {
        hasher.update(component.as_bytes());
        hasher.update([0]);
    }
    format!("{:x}", hasher.finalize())
}

pub(super) struct CacheBuildLock {
    _file: File,
}

impl CacheBuildLock {
    pub(super) fn acquire(path: &Path) -> Option<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .ok()?;
        file.try_lock().ok()?;
        Some(Self { _file: file })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_preserves_component_boundaries_and_order() {
        assert_ne!(key(&["ab", "c"]), key(&["a", "bc"]));
        assert_ne!(key(&["a", "b"]), key(&["b", "a"]));
    }

    #[test]
    fn cache_build_lock_allows_only_one_builder() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.lock");
        let first = CacheBuildLock::acquire(&path).unwrap();

        assert!(CacheBuildLock::acquire(&path).is_none());
        drop(first);
        assert!(CacheBuildLock::acquire(&path).is_some());
    }
}
