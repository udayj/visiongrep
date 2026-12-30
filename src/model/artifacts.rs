use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::embedding::EmbeddingContract;
use crate::error::VisionGrepError;
use crate::timing::{ModelMetadata, Phase, TimingRecorder};

#[cfg(target_os = "macos")]
const MODEL_CONTRACT: &str = "openclip-vit-b-32-256-datacomp-s34b-b86k-vision-coreml-fp16-v1";
#[cfg(target_os = "macos")]
const IMAGE_EMBEDDING_CONTRACT: &str = "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source=4afec35ffe57a943d569ff7ee888061830164da8;coreml=aead7fa63462c04984843c9ecd10f000e8e0d867;sha256=b31c5baaecebd1dcd551cf1355fd5a120485d56bfdf94a29aef21c03c4c3b5bb;precision=fp16;preprocess=rgb-short-edge-256-bicubic-center-crop-openai-clip-normalization-jpeg-dct-scale-min-short-edge-512";
#[cfg(target_os = "macos")]
const VISION_MODEL_REVISION: &str = "aead7fa63462c04984843c9ecd10f000e8e0d867";
// SHA-256 of the concatenated raw file digests in VISION_FILES order.
#[cfg(target_os = "macos")]
pub(super) const VISION_MODEL_SHA256: &str =
    "b31c5baaecebd1dcd551cf1355fd5a120485d56bfdf94a29aef21c03c4c3b5bb";
#[cfg(target_os = "macos")]
const VISION_PATH: &str = "datacomp_vision_fp16.mlpackage";
#[cfg(not(target_os = "macos"))]
const VISION_PATH: &str = "datacomp_vision_int8.onnx";

const VERIFIED_MANIFEST_VERSION: u32 = 1;
const VERIFIED_MANIFEST_SUFFIX: &str = ".verified.json";
#[cfg(not(target_os = "macos"))]
const MODEL_CONTRACT: &str = "openclip-vit-b-32-256-datacomp-s34b-b86k-vision-dynamic-int8-v1";
#[cfg(not(target_os = "macos"))]
const IMAGE_EMBEDDING_CONTRACT: &str = "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source=4afec35ffe57a943d569ff7ee888061830164da8;onnx=eb7afd0e67f255f36008bbd4b05cfcaeb47504f0;sha256=f6ae78a288ea20d48c0c6190200aa62dff66f5ccc4c7c2bb7f2d7999b4236ffe;quant=dynamic-int8-v1;preprocess=rgb-short-edge-256-bicubic-center-crop-openai-clip-normalization-jpeg-dct-scale-min-short-edge-512";
const QUERY_EMBEDDING_CONTRACT: &str = "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source=4afec35ffe57a943d569ff7ee888061830164da8;onnx=a363c67cc2ef29f6f3c81fab976a8e47d3da2321;sha256=613d19de6184fc323d0d09b4c69001567233cf000c551ab5d48edce2f423f265;tokenizer_sha256=72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85;tokens=openclip-77-trim-eot";
const OPENCLIP_MODEL_REVISION: &str = "4afec35ffe57a943d569ff7ee888061830164da8";
#[cfg(not(target_os = "macos"))]
const VISION_MODEL_REVISION: &str = "eb7afd0e67f255f36008bbd4b05cfcaeb47504f0";
const TEXT_MODEL_REVISION: &str = "a363c67cc2ef29f6f3c81fab976a8e47d3da2321";
const TOKENIZER_REVISION: &str = OPENCLIP_MODEL_REVISION;

#[cfg(not(target_os = "macos"))]
pub(super) const VISION_MODEL_SHA256: &str =
    "f6ae78a288ea20d48c0c6190200aa62dff66f5ccc4c7c2bb7f2d7999b4236ffe";
pub(super) const TEXT_MODEL_SHA256: &str =
    "613d19de6184fc323d0d09b4c69001567233cf000c551ab5d48edce2f423f265";
const TOKENIZER_SHA256: &str = "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85";
#[cfg(not(target_os = "macos"))]
const VISION_MODEL_SIZE: u64 = 118_843_779;
const TEXT_MODEL_SIZE: u64 = 255_247_120;
const TOKENIZER_SIZE: u64 = 2_224_081;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArtifactVerification {
    Fast,
    Full,
}

/// A pinned Hugging Face file: the download location and the content it must have.
#[derive(Debug, Clone, Copy)]
struct ArtifactSpec {
    name: &'static str,
    repository: &'static str,
    revision: &'static str,
    file: &'static str,
    sha256: &'static str,
    size: u64,
}

impl ArtifactSpec {
    /// Derives the URL from the pinned revision so the two cannot drift apart.
    fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repository, self.revision, self.file,
        )
    }
}

#[cfg(not(target_os = "macos"))]
const VISION_MODEL: ArtifactSpec = ArtifactSpec {
    name: "CLIP vision model",
    repository: "udayjjw/visiongrep",
    revision: VISION_MODEL_REVISION,
    file: "visual-int8-e.onnx",
    sha256: VISION_MODEL_SHA256,
    size: VISION_MODEL_SIZE,
};
#[cfg(target_os = "macos")]
const VISION_FILES: [ArtifactSpec; 3] = [
    ArtifactSpec {
        name: "Core ML manifest",
        repository: "udayjjw/visiongrep",
        revision: VISION_MODEL_REVISION,
        file: "datacomp_vision_fp16.mlpackage/Manifest.json",
        sha256: "e2e6ab23fa6501f1d1fdacdba7b608463daaca8a7ae93df1ec3c0e42cf1f532f",
        size: 617,
    },
    ArtifactSpec {
        name: "Core ML vision model",
        repository: "udayjjw/visiongrep",
        revision: VISION_MODEL_REVISION,
        file: "datacomp_vision_fp16.mlpackage/Data/com.apple.CoreML/model.mlmodel",
        sha256: "636b79715ae3df93ff7fb82295912d0d8458939bcb610d69c3f9b8a27f223ff9",
        size: 166_282,
    },
    ArtifactSpec {
        name: "Core ML weights",
        repository: "udayjjw/visiongrep",
        revision: VISION_MODEL_REVISION,
        file: "datacomp_vision_fp16.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
        sha256: "ef924b204627d82a244da2a7e27fefff1c194473d3279ea1cc8ffe275268cb25",
        size: 175_743_104,
    },
];
const TEXT_MODEL: ArtifactSpec = ArtifactSpec {
    name: "CLIP text model",
    repository: "udayjjw/visiongrep",
    revision: TEXT_MODEL_REVISION,
    file: "textual-dynamic-fp32.onnx",
    sha256: TEXT_MODEL_SHA256,
    size: TEXT_MODEL_SIZE,
};
const TOKENIZER: ArtifactSpec = ArtifactSpec {
    name: "CLIP tokenizer",
    repository: "laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K",
    revision: TOKENIZER_REVISION,
    file: "tokenizer.json",
    sha256: TOKENIZER_SHA256,
    size: TOKENIZER_SIZE,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ArtifactIdentity {
    size: u64,
    modified_unix_ns: u128,
}

/// Records that the file with `identity` was hashed and matched `sha256`.
///
/// The digest alone identifies the content, so the manifest stores nothing else about the spec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct VerifiedArtifactManifest {
    version: u32,
    sha256: String,
    identity: ArtifactIdentity,
}

#[derive(Debug, Clone)]
pub(crate) struct ModelPaths {
    pub(crate) vision_model: PathBuf,
    pub(crate) text_model: PathBuf,
    pub(crate) tokenizer: PathBuf,
}

impl ModelPaths {
    pub(super) fn in_dir(model_dir: &Path) -> Self {
        Self {
            vision_model: model_dir.join(VISION_PATH),
            text_model: model_dir.join("datacomp_text_dynamic.onnx"),
            tokenizer: model_dir.join("datacomp_tokenizer.json"),
        }
    }
}

pub(crate) enum ArtifactEvent {
    #[cfg(target_os = "macos")]
    CompilingVision,
    DownloadStarted {
        artifact: &'static str,
    },
    ContentLength {
        bytes: u64,
    },
    BytesRead {
        bytes: u64,
    },
    DownloadFinished,
}

pub(crate) fn model_paths() -> Result<ModelPaths, VisionGrepError> {
    let model_dir = model_dir()?;
    fs::create_dir_all(&model_dir).map_err(|source| VisionGrepError::ArtifactFile {
        operation: "creating model cache directory",
        path: model_dir.clone(),
        source,
    })?;

    Ok(ModelPaths::in_dir(&model_dir))
}

pub(super) fn model_dir() -> Result<PathBuf, VisionGrepError> {
    Ok(cache_dir()?.join("models"))
}

pub(crate) fn timing_metadata() -> ModelMetadata {
    ModelMetadata {
        contract: MODEL_CONTRACT,
        vision_revision: VISION_MODEL_REVISION,
        vision_sha256: VISION_MODEL_SHA256,
        text_revision: TEXT_MODEL_REVISION,
        text_sha256: TEXT_MODEL_SHA256,
        tokenizer_revision: TOKENIZER_REVISION,
        tokenizer_sha256: TOKENIZER_SHA256,
    }
}

pub(crate) fn embedding_contract() -> EmbeddingContract {
    EmbeddingContract {
        image: IMAGE_EMBEDDING_CONTRACT,
        query: QUERY_EMBEDDING_CONTRACT,
    }
}

pub(crate) fn ensure_vision_artifacts(
    paths: &ModelPaths,
    on_event: &mut impl FnMut(ArtifactEvent),
    timing: &mut TimingRecorder,
    verification: ArtifactVerification,
) -> Result<(), VisionGrepError> {
    #[cfg(target_os = "macos")]
    {
        let parent = paths.vision_model.parent().ok_or_else(|| {
            VisionGrepError::ArtifactDestinationWithoutParent {
                path: paths.vision_model.clone(),
            }
        })?;
        for spec in VISION_FILES {
            ensure_artifact(
                spec,
                &parent.join(spec.file),
                on_event,
                timing,
                verification,
            )?;
        }
        if !super::vision::compiled_path(&paths.vision_model).is_dir() {
            on_event(ArtifactEvent::CompilingVision);
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    ensure_artifact(
        VISION_MODEL,
        &paths.vision_model,
        on_event,
        timing,
        verification,
    )
}

pub(crate) fn ensure_text_artifacts(
    paths: &ModelPaths,
    on_event: &mut impl FnMut(ArtifactEvent),
    timing: &mut TimingRecorder,
    verification: ArtifactVerification,
) -> Result<(), VisionGrepError> {
    ensure_artifact(
        TEXT_MODEL,
        &paths.text_model,
        on_event,
        timing,
        verification,
    )?;
    ensure_artifact(TOKENIZER, &paths.tokenizer, on_event, timing, verification)?;

    Ok(())
}

pub(crate) fn text_artifacts_verified(paths: &ModelPaths) -> Result<bool, VisionGrepError> {
    Ok(verified_manifest_matches(TEXT_MODEL, &paths.text_model)?
        && verified_manifest_matches(TOKENIZER, &paths.tokenizer)?)
}

pub(crate) fn cache_dir() -> Result<PathBuf, VisionGrepError> {
    if let Some(cache_home) = std::env::var_os("XDG_CACHE_HOME").filter(|path| !path.is_empty()) {
        return Ok(PathBuf::from(cache_home).join("visiongrep"));
    }
    let home = std::env::var_os("HOME").ok_or(VisionGrepError::HomeDirectory)?;
    Ok(PathBuf::from(home).join(".cache").join("visiongrep"))
}

/// Uses an identity-bound install manifest on the common path and hashes on every uncertain path.
fn ensure_artifact(
    spec: ArtifactSpec,
    destination: &Path,
    on_event: &mut impl FnMut(ArtifactEvent),
    timing: &mut TimingRecorder,
    verification: ArtifactVerification,
) -> Result<(), VisionGrepError> {
    let validation_started = timing.start();
    if verification == ArtifactVerification::Fast && verified_manifest_matches(spec, destination)? {
        timing.record(Phase::ArtifactValidation, validation_started);
        return Ok(());
    }

    let valid = if destination.exists() {
        validate_artifact(spec, destination)?
    } else {
        false
    };
    timing.record(Phase::ArtifactValidation, validation_started);
    if valid {
        write_verified_manifest(spec, destination)?;
        return Ok(());
    }

    let download_started = timing.start();
    let result = download_artifact(spec, destination, on_event);
    timing.record(Phase::ArtifactDownload, download_started);
    result
}

fn validate_artifact(spec: ArtifactSpec, destination: &Path) -> Result<bool, VisionGrepError> {
    let metadata = destination
        .metadata()
        .map_err(|source| VisionGrepError::ArtifactFile {
            operation: "reading artifact metadata",
            path: destination.to_owned(),
            source,
        })?;
    if metadata.len() != spec.size {
        return Ok(false);
    }
    Ok(sha256_file(destination)? == spec.sha256)
}

fn verified_manifest_matches(
    spec: ArtifactSpec,
    destination: &Path,
) -> Result<bool, VisionGrepError> {
    if !destination.exists() {
        return Ok(false);
    }
    let Some(identity) = artifact_identity(destination)? else {
        return Ok(false);
    };
    let marker_path = verified_manifest_path(destination);
    let manifest = match File::open(&marker_path) {
        Ok(file) => serde_json::from_reader::<_, VerifiedArtifactManifest>(file).ok(),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => None,
        Err(source) => {
            return Err(VisionGrepError::ArtifactFile {
                operation: "opening verified artifact manifest",
                path: marker_path,
                source,
            });
        }
    };

    Ok(manifest.is_some_and(|manifest| {
        manifest.version == VERIFIED_MANIFEST_VERSION
            && manifest.sha256 == spec.sha256
            && manifest.identity == identity
    }))
}

fn artifact_identity(path: &Path) -> Result<Option<ArtifactIdentity>, VisionGrepError> {
    let metadata = path
        .metadata()
        .map_err(|source| VisionGrepError::ArtifactFile {
            operation: "reading artifact identity",
            path: path.to_owned(),
            source,
        })?;
    let modified = metadata
        .modified()
        .map_err(|source| VisionGrepError::ArtifactFile {
            operation: "reading artifact modification time",
            path: path.to_owned(),
            source,
        })?;
    let Ok(modified) = modified.duration_since(UNIX_EPOCH) else {
        return Ok(None);
    };
    Ok(Some(ArtifactIdentity {
        size: metadata.len(),
        modified_unix_ns: modified.as_nanos(),
    }))
}

fn write_verified_manifest(spec: ArtifactSpec, destination: &Path) -> Result<(), VisionGrepError> {
    let Some(identity) = artifact_identity(destination)? else {
        return Ok(());
    };
    let manifest = VerifiedArtifactManifest {
        version: VERIFIED_MANIFEST_VERSION,
        sha256: spec.sha256.to_owned(),
        identity,
    };
    let marker_path = verified_manifest_path(destination);
    let parent =
        marker_path
            .parent()
            .ok_or_else(|| VisionGrepError::ArtifactDestinationWithoutParent {
                path: marker_path.clone(),
            })?;
    let mut temporary =
        NamedTempFile::new_in(parent).map_err(|source| VisionGrepError::ArtifactFile {
            operation: "creating verified artifact manifest",
            path: marker_path.clone(),
            source,
        })?;
    serde_json::to_writer(temporary.as_file_mut(), &manifest).map_err(|source| {
        VisionGrepError::ArtifactManifestSerialize {
            path: marker_path.clone(),
            source,
        }
    })?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|source| VisionGrepError::ArtifactFile {
            operation: "syncing verified artifact manifest",
            path: marker_path.clone(),
            source,
        })?;
    temporary
        .persist(&marker_path)
        .map_err(|error| VisionGrepError::ArtifactFile {
            operation: "installing verified artifact manifest",
            path: marker_path,
            source: error.error,
        })?;
    Ok(())
}

fn verified_manifest_path(destination: &Path) -> PathBuf {
    let mut path = OsString::from(destination.as_os_str());
    path.push(VERIFIED_MANIFEST_SUFFIX);
    PathBuf::from(path)
}

/// Streams an artifact into a sibling temporary file before replacing the final destination.
///
/// Transfer events keep installation independent of terminal presentation. The destination remains
/// untouched until the complete response is written, so a partial download cannot be mistaken for
/// a usable model on the next run.
fn download_artifact(
    spec: ArtifactSpec,
    destination: &Path,
    on_event: &mut impl FnMut(ArtifactEvent),
) -> Result<(), VisionGrepError> {
    on_event(ArtifactEvent::DownloadStarted {
        artifact: spec.name,
    });
    let url = spec.url();
    let mut response = reqwest::blocking::get(&url)
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|source| VisionGrepError::DownloadRequest {
            artifact: spec.name,
            url,
            source,
        })?;
    let content_length = response.content_length();
    install_download(spec, &mut response, content_length, destination, on_event)
}

fn install_download(
    spec: ArtifactSpec,
    response: &mut impl Read,
    content_length: Option<u64>,
    destination: &Path,
    on_event: &mut impl FnMut(ArtifactEvent),
) -> Result<(), VisionGrepError> {
    if let Some(bytes) = content_length {
        if bytes != spec.size {
            return Err(VisionGrepError::ArtifactSize {
                file: destination.to_owned(),
                expected: spec.size,
                actual: bytes,
            });
        }
        on_event(ArtifactEvent::ContentLength { bytes });
    }

    let parent =
        destination
            .parent()
            .ok_or_else(|| VisionGrepError::ArtifactDestinationWithoutParent {
                path: destination.to_owned(),
            })?;
    fs::create_dir_all(parent).map_err(|source| VisionGrepError::ArtifactFile {
        operation: "creating artifact directory",
        path: parent.to_owned(),
        source,
    })?;
    let mut temporary =
        NamedTempFile::new_in(parent).map_err(|source| VisionGrepError::ArtifactFile {
            operation: "creating temporary download",
            path: parent.to_owned(),
            source,
        })?;
    let mut buffer = [0_u8; 64 * 1024];
    let mut hasher = Sha256::new();
    let mut total_bytes = 0_u64;
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|source| VisionGrepError::DownloadRead {
                artifact: spec.name,
                url: spec.url(),
                source,
            })?;
        if read == 0 {
            break;
        }
        temporary
            .write_all(&buffer[..read])
            .map_err(|source| VisionGrepError::ArtifactFile {
                operation: "writing temporary download",
                path: temporary.path().to_owned(),
                source,
            })?;
        let bytes = u64::try_from(read).map_err(|source| VisionGrepError::NumericConversion {
            context: "updating download progress",
            source,
        })?;
        hasher.update(&buffer[..read]);
        total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
            VisionGrepError::Io(std::io::Error::other("artifact byte count overflow"))
        })?;
        on_event(ArtifactEvent::BytesRead { bytes });
    }
    if total_bytes != spec.size {
        return Err(VisionGrepError::ArtifactSize {
            file: destination.to_owned(),
            expected: spec.size,
            actual: total_bytes,
        });
    }

    let actual = format!("{:x}", hasher.finalize());
    if actual != spec.sha256 {
        return Err(VisionGrepError::Checksum {
            file: destination.to_owned(),
            expected: spec.sha256.to_owned(),
            actual,
        });
    }

    temporary
        .as_file()
        .sync_all()
        .map_err(|source| VisionGrepError::ArtifactFile {
            operation: "syncing verified download",
            path: temporary.path().to_owned(),
            source,
        })?;

    temporary
        .persist(destination)
        .map_err(|error| VisionGrepError::ArtifactFile {
            operation: "installing verified download",
            path: destination.to_owned(),
            source: error.error,
        })?;
    write_verified_manifest(spec, destination)?;
    on_event(ArtifactEvent::DownloadFinished);

    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, VisionGrepError> {
    let mut file = File::open(path).map_err(|source| VisionGrepError::ArtifactFile {
        operation: "opening artifact for checksum verification",
        path: path.to_owned(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];

    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|source| VisionGrepError::ArtifactFile {
                operation: "reading artifact for checksum verification",
                path: path.to_owned(),
                source,
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }

    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, ErrorKind};

    use super::*;

    const VERIFIED_SHA256: &str =
        "2127de9293abf1503418b9f78b3d530cdd2263417064815ee46b7ecdf1215ddc";
    const GOOD_SHA256: &str = "770e607624d689265ca6c44884d0807d9b054d23c473c106c72be9de08b7376c";

    fn spec(sha256: &'static str, size: u64) -> ArtifactSpec {
        ArtifactSpec {
            name: "test artifact",
            repository: "example/artifacts",
            revision: "revision-a",
            file: "artifact.bin",
            sha256,
            size,
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn package_digest_covers_the_pinned_files() {
        let mut digest = Sha256::new();
        for spec in VISION_FILES {
            assert!(Path::new(spec.file).starts_with(VISION_PATH));
            for i in (0..64).step_by(2) {
                digest.update([u8::from_str_radix(&spec.sha256[i..i + 2], 16).unwrap()]);
            }
        }
        assert_eq!(format!("{:x}", digest.finalize()), VISION_MODEL_SHA256);
    }

    #[test]
    fn artifact_urls_resolve_the_pinned_revision() {
        for (spec, url) in [
            #[cfg(not(target_os = "macos"))]
            (
                VISION_MODEL,
                "https://huggingface.co/udayjjw/visiongrep/resolve/eb7afd0e67f255f36008bbd4b05cfcaeb47504f0/visual-int8-e.onnx",
            ),
            (
                TEXT_MODEL,
                "https://huggingface.co/udayjjw/visiongrep/resolve/a363c67cc2ef29f6f3c81fab976a8e47d3da2321/textual-dynamic-fp32.onnx",
            ),
            (
                TOKENIZER,
                "https://huggingface.co/laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K/resolve/4afec35ffe57a943d569ff7ee888061830164da8/tokenizer.json",
            ),
        ] {
            assert_eq!(spec.url(), url);
        }
    }

    /// The contracts stay literal so a persisted-format change is a visible edit, but every pinned
    /// revision and digest they mention must match the artifacts actually installed.
    #[test]
    fn embedding_contracts_name_the_pinned_artifacts() {
        #[cfg(target_os = "macos")]
        let image = format!(
            "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source={OPENCLIP_MODEL_REVISION};coreml={VISION_MODEL_REVISION};sha256={VISION_MODEL_SHA256};precision=fp16;preprocess=rgb-short-edge-256-bicubic-center-crop-openai-clip-normalization-jpeg-dct-scale-min-short-edge-512"
        );
        #[cfg(not(target_os = "macos"))]
        let image = format!(
            "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source={OPENCLIP_MODEL_REVISION};onnx={};sha256={};quant=dynamic-int8-v1;preprocess=rgb-short-edge-256-bicubic-center-crop-openai-clip-normalization-jpeg-dct-scale-min-short-edge-512",
            VISION_MODEL.revision, VISION_MODEL.sha256,
        );
        let query = format!(
            "openclip-vit-b-32-256-datacomp-s34b-b86k-v1;source={OPENCLIP_MODEL_REVISION};onnx={};sha256={};tokenizer_sha256={};tokens=openclip-77-trim-eot",
            TEXT_MODEL.revision, TEXT_MODEL.sha256, TOKENIZER.sha256,
        );

        assert_eq!(IMAGE_EMBEDDING_CONTRACT, image);
        assert_eq!(QUERY_EMBEDDING_CONTRACT, query);
    }

    #[test]
    fn download_accepts_a_response_without_content_length() {
        const BODY: &[u8] = b"verified artifact";
        let mut response = Cursor::new(BODY);
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        let mut events = Vec::new();

        install_download(
            spec(VERIFIED_SHA256, BODY.len() as u64),
            &mut response,
            None,
            &destination,
            &mut |event| events.push(event),
        )
        .unwrap();

        assert_eq!(fs::read(&destination).unwrap(), BODY);
        assert!(
            verified_manifest_matches(spec(VERIFIED_SHA256, BODY.len() as u64), &destination,)
                .unwrap()
        );
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, ArtifactEvent::ContentLength { .. }))
        );
        assert!(matches!(
            events.last(),
            Some(ArtifactEvent::DownloadFinished)
        ));
    }

    #[test]
    fn existing_verified_artifact_does_not_download_again() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        fs::write(&destination, b"verified artifact").unwrap();
        let mut events = Vec::new();
        let mut timing = TimingRecorder::new(true, timing_metadata());
        let spec = spec(VERIFIED_SHA256, 17);
        write_verified_manifest(spec, &destination).unwrap();

        ensure_artifact(
            spec,
            &destination,
            &mut |event| events.push(event),
            &mut timing,
            ArtifactVerification::Fast,
        )
        .unwrap();

        assert!(events.is_empty());
        assert_eq!(timing.phase_invocations(Phase::ArtifactValidation), 1);
    }

    #[test]
    fn checksum_failure_preserves_the_existing_artifact() {
        let mut response = Cursor::new(b"bad");
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        fs::write(&destination, b"previous artifact").unwrap();

        let error = install_download(
            spec(GOOD_SHA256, 3),
            &mut response,
            Some(3),
            &destination,
            &mut |_| {},
        )
        .unwrap_err();

        assert!(matches!(error, VisionGrepError::Checksum { .. }));
        assert_eq!(fs::read(destination).unwrap(), b"previous artifact");
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn incorrect_content_length_is_rejected_before_reading_the_body() {
        for advertised_size in [3, 5] {
            let directory = tempfile::tempdir().unwrap();
            let destination = directory.path().join("artifact.bin");
            fs::write(&destination, b"previous artifact").unwrap();
            let mut response = Cursor::new(b"good");
            let error = install_download(
                spec(GOOD_SHA256, 4),
                &mut response,
                Some(advertised_size),
                &destination,
                &mut |_| panic!("a rejected content length must not report download progress"),
            )
            .unwrap_err();

            assert!(matches!(
                error,
                VisionGrepError::ArtifactSize { file, expected: 4, actual }
                    if file == destination && actual == advertised_size
            ));
            assert_eq!(response.position(), 0);
            assert_eq!(fs::read(&destination).unwrap(), b"previous artifact");
            assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
        }
    }

    #[test]
    fn incorrect_body_size_preserves_the_installed_artifact_and_manifest() {
        for body in [b"goo".as_slice(), b"good!".as_slice()] {
            for content_length in [None, Some(4)] {
                let directory = tempfile::tempdir().unwrap();
                let destination = directory.path().join("artifact.bin");
                let spec = spec(GOOD_SHA256, 4);
                fs::write(&destination, b"good").unwrap();
                write_verified_manifest(spec, &destination).unwrap();
                let marker = verified_manifest_path(&destination);
                let original_manifest = fs::read(&marker).unwrap();
                let mut events = Vec::new();
                let error = install_download(
                    spec,
                    &mut Cursor::new(body),
                    content_length,
                    &destination,
                    &mut |event| events.push(event),
                )
                .unwrap_err();

                assert!(matches!(
                    error,
                    VisionGrepError::ArtifactSize { file, expected: 4, actual }
                        if file == destination && actual == u64::try_from(body.len()).unwrap()
                ));
                assert_eq!(fs::read(&destination).unwrap(), b"good");
                assert_eq!(fs::read(&marker).unwrap(), original_manifest);
                assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 2);
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, ArtifactEvent::DownloadFinished))
                );
            }
        }
    }

    #[test]
    fn stale_manifest_falls_back_to_full_verification_and_is_replaced() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        fs::write(&destination, b"verified artifact").unwrap();
        let old_spec = spec(GOOD_SHA256, 17);
        let current_spec = spec(VERIFIED_SHA256, 17);
        write_verified_manifest(old_spec, &destination).unwrap();
        assert!(!verified_manifest_matches(current_spec, &destination).unwrap());
        let mut timing = TimingRecorder::disabled(timing_metadata());

        ensure_artifact(
            current_spec,
            &destination,
            &mut |_| {},
            &mut timing,
            ArtifactVerification::Fast,
        )
        .unwrap();

        assert!(verified_manifest_matches(current_spec, &destination).unwrap());
    }

    #[test]
    fn explicit_full_verification_detects_corruption_even_with_a_marker() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        let spec = spec(VERIFIED_SHA256, 17);
        fs::write(&destination, b"verified artifact").unwrap();
        write_verified_manifest(spec, &destination).unwrap();
        fs::write(&destination, b"corrupted-artifac").unwrap();

        assert!(!validate_artifact(spec, &destination).unwrap());
    }

    #[test]
    fn malformed_manifest_is_never_trusted() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        let spec = spec(VERIFIED_SHA256, 17);
        fs::write(&destination, b"verified artifact").unwrap();
        fs::write(verified_manifest_path(&destination), b"not json").unwrap();

        assert!(!verified_manifest_matches(spec, &destination).unwrap());
    }

    #[test]
    fn interrupted_install_preserves_destination_and_never_writes_marker() {
        struct InterruptedReader {
            first_read: bool,
        }

        impl Read for InterruptedReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                if self.first_read {
                    return Err(std::io::Error::new(
                        ErrorKind::ConnectionReset,
                        "interrupted",
                    ));
                }
                self.first_read = true;
                buffer[..2].copy_from_slice(b"pa");
                Ok(2)
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("artifact.bin");
        fs::write(&destination, b"previous artifact").unwrap();
        let mut response = InterruptedReader { first_read: false };

        let error = install_download(
            spec(GOOD_SHA256, 4),
            &mut response,
            None,
            &destination,
            &mut |_| {},
        )
        .unwrap_err();

        assert!(matches!(error, VisionGrepError::DownloadRead { .. }));
        assert_eq!(fs::read(&destination).unwrap(), b"previous artifact");
        assert!(!verified_manifest_path(&destination).exists());
    }
}
