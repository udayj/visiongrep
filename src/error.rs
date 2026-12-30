use std::path::PathBuf;

use ort::session::builder::SessionBuilder;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ImagePreparationError {
    #[error("failed to decode image {path}: {source}")]
    Decode {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[error(
        "image {path} is too large to process safely ({width}x{height}, {decoded_bytes} decoded bytes, approximately {estimated_working_bytes} working bytes)"
    )]
    TooLarge {
        path: PathBuf,
        width: u32,
        height: u32,
        decoded_bytes: u64,
        estimated_working_bytes: u64,
    },

    #[error("image {path} has invalid dimensions {width}x{height}")]
    InvalidDimensions {
        path: PathBuf,
        width: u32,
        height: u32,
    },

    #[error("failed to read RAW image {path}: {source}")]
    RawRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to locate the JPEG preview in RAW image {path}: {source}")]
    RawContainer {
        path: PathBuf,
        #[source]
        source: RawContainerError,
    },

    #[error(
        "RAW image {path} has a {width}x{height} preview; the short edge must be at least 256 pixels"
    )]
    RawPreviewTooSmall {
        path: PathBuf,
        width: u32,
        height: u32,
    },

    #[cfg(target_os = "macos")]
    #[error("ImageIO could not decode HEIC image {path}")]
    PlatformDecode { path: PathBuf },
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum RawContainerError {
    #[error("unrecognized RAW container header")]
    UnrecognizedHeader,
    #[error("truncated RAW container")]
    Truncated,
    #[error("RAW container offset or length is out of bounds")]
    OffsetOutOfBounds,
    #[error("too many TIFF directories or directory entries")]
    TooManyIfds,
    #[error("TIFF directory offsets form a cycle")]
    IfdCycle,
    #[error("too many ISO-BMFF boxes")]
    TooManyBoxes,
    #[error("no usable JPEG preview")]
    NoPreview,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum EmbeddingError {
    #[error("expected {expected} values, got {actual}")]
    Dimension { expected: usize, actual: usize },

    #[error("expected {expected} bytes, got {actual}")]
    ByteLength { expected: usize, actual: usize },

    #[error("contains a non-finite value")]
    NonFinite,

    #[error("has invalid L2 norm {norm}")]
    Norm { norm: f32 },
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum VisionGrepError {
    #[cfg(target_os = "macos")]
    #[error("Core ML compile failed for {path} ({domain} {code}): {description}")]
    CoreMlCompile {
        path: PathBuf,
        domain: String,
        code: isize,
        description: String,
    },
    #[cfg(target_os = "macos")]
    #[error("Core ML load failed for {path} ({domain} {code}): {description}")]
    CoreMlLoad {
        path: PathBuf,
        domain: String,
        code: isize,
        description: String,
    },
    #[cfg(target_os = "macos")]
    #[error("Core ML prediction failed for {path} ({domain} {code}): {description}")]
    CoreMlPrediction {
        path: PathBuf,
        domain: String,
        code: isize,
        description: String,
    },
    #[cfg(target_os = "macos")]
    #[error("invalid Core ML file URL for {path}")]
    CoreMlPath { path: PathBuf },
    #[cfg(target_os = "macos")]
    #[error("invalid Core ML tensor: {reason}")]
    CoreMlTensor { reason: &'static str },

    #[error("too many results for contact sheet {path} ({count})")]
    ContactSheetTooLarge { path: PathBuf, count: usize },

    #[error("failed to write contact sheet {path}: {source}")]
    ContactSheetWrite {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[error("the {model} model session lock was poisoned")]
    ModelSessionPoisoned { model: &'static str },

    #[error("failed to create or lock index lock {path}: {source}")]
    IndexLock {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("{message}")]
    SocketRemote { message: String },

    #[error("failed to download {artifact} from {url}: {source}")]
    DownloadRequest {
        artifact: &'static str,
        url: String,
        #[source]
        source: reqwest::Error,
    },

    #[error("failed while reading download stream for {artifact} from {url}: {source}")]
    DownloadRead {
        artifact: &'static str,
        url: String,
        #[source]
        source: std::io::Error,
    },

    #[error("checksum mismatch for {file}: expected {expected}, got {actual}")]
    Checksum {
        file: PathBuf,
        expected: String,
        actual: String,
    },

    #[error("artifact size mismatch for {file}: expected {expected} bytes, got {actual}")]
    ArtifactSize {
        file: PathBuf,
        expected: u64,
        actual: u64,
    },

    #[error("failed to serialize verified artifact manifest at {path}: {source}")]
    ArtifactManifestSerialize {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("artifact destination has no parent directory: {path}")]
    ArtifactDestinationWithoutParent { path: PathBuf },

    #[error("failed while {operation} at {path}: {source}")]
    ArtifactFile {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to decode image {path}: {source}")]
    ImageDecode {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[error(
        "image {path} is too large to process safely ({width}x{height}, {decoded_bytes} decoded bytes, approximately {estimated_working_bytes} working bytes)"
    )]
    ImageTooLarge {
        path: PathBuf,
        width: u32,
        height: u32,
        decoded_bytes: u64,
        estimated_working_bytes: u64,
    },

    #[error("image {path} has invalid dimensions {width}x{height}")]
    InvalidImageDimensions {
        path: PathBuf,
        width: u32,
        height: u32,
    },

    #[error(transparent)]
    ImagePreparation(ImagePreparationError),

    #[error("an image preprocessing worker panicked")]
    ImagePreprocessingWorkerPanicked,

    #[error("failed to create image preprocessing workers: {source}")]
    ImagePreprocessingPool {
        #[source]
        source: rayon::ThreadPoolBuildError,
    },

    #[error("failed to assemble a vision inference batch: {source}")]
    ImageBatchShape {
        #[source]
        source: ndarray::ShapeError,
    },

    #[error("vision inference returned {actual} embeddings for {expected} prepared images")]
    ImageBatchResultCount { expected: usize, actual: usize },

    #[error("failed to read image metadata for {path}: {source}")]
    ImageMetadata {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to read --files0-from {path}: {source}")]
    FileListRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("empty path at entry {entry} in --files0-from {path}")]
    EmptyFileListEntry { path: PathBuf, entry: usize },

    #[error("failed to resolve listed file {path}: {source}")]
    ListedFileResolve {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    // Only a bug in list handling can produce a ranked path absent from the list.
    #[error("no supplied path for ranked image {path}")]
    MissingListedPath { path: PathBuf },

    #[error("listed path is not a regular file: {path}")]
    ListedPathNotFile { path: PathBuf },

    #[error("search path does not exist: {path}")]
    SearchPathMissing { path: PathBuf },

    #[error("search path is not a directory: {path}")]
    SearchPathNotDirectory { path: PathBuf },

    #[error("failed to resolve search path {path}: {source}")]
    SearchPathResolve {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to open query image {path}: {source}")]
    QueryImageOpen {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("query image is not a regular file: {path}")]
    QueryImageNotFile { path: PathBuf },

    #[error("discovered image {path} is outside search root {root}")]
    ImageOutsideSearchRoot { path: PathBuf, root: PathBuf },

    #[error("model file missing: {path}")]
    ModelMissing { path: PathBuf },

    #[error("ONNX Runtime error: {0}")]
    Inference(#[from] ort::Error),

    #[error("ONNX session builder error: {source}")]
    SessionBuilder {
        #[source]
        source: Box<ort::Error<SessionBuilder>>,
    },

    #[error("model did not return an output tensor")]
    MissingModelOutput,

    #[error("model returned output shape {actual:?}; expected {expected:?}")]
    UnexpectedModelOutputShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("index error: {0}")]
    Index(#[from] rusqlite::Error),

    #[error("failed while {operation} image index at {path}: {source}")]
    IndexFile {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("staged image index at {path} failed its integrity check: {detail}")]
    IndexIntegrity { path: PathBuf, detail: String },

    #[error("image index version {found} is newer than the supported version {supported}")]
    IndexVersionTooNew { found: i64, supported: i64 },

    #[error("index path must name a database file: {path}")]
    IndexPathWithoutFileName { path: PathBuf },

    #[error("index path is a directory: {path}")]
    IndexPathIsDirectory { path: PathBuf },

    #[error("image index at {index} belongs to search root {found}, not requested root {expected}")]
    IndexRootMismatch {
        index: PathBuf,
        expected: PathBuf,
        found: PathBuf,
    },

    #[error("image index at {path} is missing required metadata key {key}")]
    IndexMetadataMissing { path: PathBuf, key: &'static str },

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("failed to serialize JSON results: {source}")]
    JsonOutput {
        #[source]
        source: serde_json::Error,
    },

    #[error("failed to serialize timing JSON: {source}")]
    TimingSerialize {
        #[source]
        source: serde_json::Error,
    },

    #[error("failed while {operation} timing output at {path}: {source}")]
    TimingFile {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("cannot represent non-UTF-8 path in JSON: {path}")]
    NonUtf8JsonPath { path: PathBuf },

    #[error("failed to locate home directory")]
    HomeDirectory,

    #[error("the tokenizer loading thread panicked")]
    TextModelLoadThreadPanicked,

    #[error("failed to load tokenizer from {path}: {source}")]
    TokenizerLoad {
        path: PathBuf,
        #[source]
        source: tokenizers::Error,
    },

    #[error("failed to encode query with tokenizer: {source}")]
    TokenizerEncode {
        query: String,
        #[source]
        source: tokenizers::Error,
    },

    #[error("model produced an invalid {kind} embedding: {source}")]
    InvalidModelEmbedding {
        kind: &'static str,
        #[source]
        source: EmbeddingError,
    },

    #[error("cached embedding for {path} is invalid: {source}")]
    InvalidCachedImageEmbedding {
        path: PathBuf,
        #[source]
        source: EmbeddingError,
    },

    #[error("cached query embedding is invalid: {source}")]
    InvalidCachedQueryEmbedding {
        #[source]
        source: EmbeddingError,
    },

    #[error("image modification time is outside the supported range: {path}")]
    ImageTimestampOutOfRange { path: PathBuf },

    #[error("image file size is outside the supported range: {path}")]
    ImageSizeOutOfRange { path: PathBuf },

    #[error("numeric conversion failed while {context}: {source}")]
    NumericConversion {
        context: &'static str,
        #[source]
        source: std::num::TryFromIntError,
    },
}

impl VisionGrepError {
    pub(crate) fn is_broken_pipe(&self) -> bool {
        match self {
            Self::Io(source) => source.kind() == std::io::ErrorKind::BrokenPipe,
            Self::JsonOutput { source } => {
                source.io_error_kind() == Some(std::io::ErrorKind::BrokenPipe)
            }
            _ => false,
        }
    }
}

impl From<ImagePreparationError> for VisionGrepError {
    fn from(error: ImagePreparationError) -> Self {
        match error {
            ImagePreparationError::Decode { path, source } => Self::ImageDecode { path, source },
            ImagePreparationError::TooLarge {
                path,
                width,
                height,
                decoded_bytes,
                estimated_working_bytes,
            } => Self::ImageTooLarge {
                path,
                width,
                height,
                decoded_bytes,
                estimated_working_bytes,
            },
            ImagePreparationError::InvalidDimensions {
                path,
                width,
                height,
            } => Self::InvalidImageDimensions {
                path,
                width,
                height,
            },
            ImagePreparationError::RawRead { .. }
            | ImagePreparationError::RawContainer { .. }
            | ImagePreparationError::RawPreviewTooSmall { .. } => Self::ImagePreparation(error),
            #[cfg(target_os = "macos")]
            ImagePreparationError::PlatformDecode { .. } => Self::ImagePreparation(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, ErrorKind};

    use super::*;

    #[test]
    fn broken_pipe_detection_distinguishes_io_json_and_other_errors() {
        for kind in [ErrorKind::BrokenPipe, ErrorKind::PermissionDenied] {
            let expected = kind == ErrorKind::BrokenPipe;
            let io_error = VisionGrepError::Io(io::Error::from(kind));
            let json_error = VisionGrepError::JsonOutput {
                source: serde_json::Error::io(io::Error::from(kind)),
            };
            assert_eq!(io_error.is_broken_pipe(), expected);
            assert_eq!(json_error.is_broken_pipe(), expected);
        }
        let syntax_error = VisionGrepError::JsonOutput {
            source: serde_json::from_slice::<serde_json::Value>(b"{").unwrap_err(),
        };
        assert!(!syntax_error.is_broken_pipe());
        assert!(
            !VisionGrepError::ModelMissing {
                path: PathBuf::from("model.onnx")
            }
            .is_broken_pipe()
        );
    }

    #[test]
    fn oversized_image_conversion_preserves_path_and_resource_requirements() {
        let path = PathBuf::from("large.png");
        let error = ImagePreparationError::TooLarge {
            path: path.clone(),
            width: 12_000,
            height: 9_000,
            decoded_bytes: 324_000_000,
            estimated_working_bytes: 972_000_000,
        };
        assert!(matches!(
            VisionGrepError::from(error),
            VisionGrepError::ImageTooLarge {
                path: actual,
                width: 12_000,
                height: 9_000,
                decoded_bytes: 324_000_000,
                estimated_working_bytes: 972_000_000,
            } if actual == path
        ));
    }

    #[test]
    fn invalid_image_dimensions_conversion_preserves_path_and_dimensions() {
        let path = PathBuf::from("empty.png");
        let error = ImagePreparationError::InvalidDimensions {
            path: path.clone(),
            width: 0,
            height: 24,
        };
        assert!(matches!(
            VisionGrepError::from(error),
            VisionGrepError::InvalidImageDimensions { path: actual, width: 0, height: 24 }
                if actual == path
        ));
    }

    #[test]
    fn image_decode_conversion_preserves_the_underlying_error() {
        let path = PathBuf::from("unreadable.png");
        let error = ImagePreparationError::Decode {
            path: path.clone(),
            source: image::ImageError::IoError(io::Error::from(ErrorKind::PermissionDenied)),
        };
        assert!(matches!(
            VisionGrepError::from(error),
            VisionGrepError::ImageDecode { path: actual, source: image::ImageError::IoError(source) }
                if actual == path && source.kind() == ErrorKind::PermissionDenied
        ));
    }
}
