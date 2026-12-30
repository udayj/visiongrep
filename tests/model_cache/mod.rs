use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "macos")]
pub(super) const VISION: &[&str] = &[
    "datacomp_vision_fp16.mlpackage/Manifest.json",
    "datacomp_vision_fp16.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "datacomp_vision_fp16.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
];
#[cfg(not(target_os = "macos"))]
pub(super) const VISION: &[&str] = &["datacomp_vision_int8.onnx"];

/// Shares installed model bytes while keeping each test's cache writes isolated.
pub(super) fn link_models(cache: &Path, artifacts: &[&str]) {
    let installed_cache = match std::env::var_os("XDG_CACHE_HOME").filter(|path| !path.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(std::env::var_os("HOME").expect("HOME must be set")).join(".cache"),
    };
    let models = cache.join("visiongrep/models");
    fs::create_dir_all(&models).unwrap();
    for name in artifacts {
        let source = installed_cache.join("visiongrep/models").join(name);
        assert!(
            source.is_file(),
            "missing {}; run cargo build and sh scripts/prepare-test-models.sh first",
            source.display(),
        );
        let destination = models.join(name);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(source.canonicalize().unwrap(), destination).unwrap();
    }
}

/// Missing or invalid fixture artifacts must fail instead of triggering network downloads.
pub(super) fn prevent_downloads(command: &mut Command) {
    command
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9")
        .env("NO_PROXY", "")
        .env_remove("https_proxy")
        .env_remove("http_proxy")
        .env_remove("all_proxy")
        .env_remove("no_proxy");
}
