use std::borrow::Cow;
use std::cell::Cell;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use block2::StackBlock;
use ndarray::{Array4, Axis};
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSProcessInfo, NSString, NSURL};

use crate::embedding::{EMBEDDING_DIM, IMAGE_SIZE_USIZE as SIDE};
use crate::error::VisionGrepError;
use crate::model::{
    ModelPaths,
    artifacts::VISION_MODEL_SHA256,
    compiled_cache::{self, CacheBuildLock},
};

pub(crate) const EXECUTION_PROVIDER: &str = "coreml";
const CACHE_VERSION: &str = "1";
const BATCH: usize = 8;
const PIXELS: usize = 3 * SIDE * SIDE;

pub(crate) struct VisionSession {
    model: Retained<MLModel>,
    path: PathBuf,
    // Keep an uncached compilation alive until after the model is released.
    _temporary: Option<Compilation>,
}

// SAFETY: MLModel has no thread affinity. The retained model never escapes this
// owner, and prediction requires exclusive access, including in the shared server.
unsafe impl Send for VisionSession {}

pub(in crate::model) fn compiled_path(package: &Path) -> PathBuf {
    let os = NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string();
    let key = compiled_cache::key(&[CACHE_VERSION, VISION_MODEL_SHA256, &os]);
    package
        .with_file_name("optimized")
        .join(format!("{key}.mlmodelc"))
}

struct Compilation(PathBuf);

impl Drop for Compilation {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Compilation {
    fn build(package: &Path) -> Result<Self, VisionGrepError> {
        let url = directory_url(package)?;
        // SAFETY: Core ML receives a retained file URL to the verified package.
        // Preparation is synchronous so the compiled model is ready for indexing.
        #[allow(deprecated)]
        let compiled = unsafe { MLModel::compileModelAtURL_error(&url) }.map_err(|error| {
            VisionGrepError::CoreMlCompile {
                path: package.to_owned(),
                domain: error.domain().to_string(),
                code: error.code(),
                description: error.localizedDescription().to_string(),
            }
        })?;
        compiled
            .to_file_path()
            .map(Self)
            .ok_or_else(|| VisionGrepError::CoreMlPath {
                path: package.to_owned(),
            })
    }

    fn persist(&self, destination: &Path) -> std::io::Result<()> {
        // The compiler chooses its own temporary volume. Stage beside the
        // destination so only a complete model can become visible.
        let parent = destination
            .parent()
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        let stage = tempfile::tempdir_in(parent)?;
        let staged = stage.path().join("model.mlmodelc");
        // Keep the original available if either publishing or loading the copy fails.
        copy_directory(&self.0, &staged)?;
        // The caller's build lock prevents another publisher racing this check and rename.
        if destination.try_exists()? {
            return Err(std::io::ErrorKind::AlreadyExists.into());
        }
        fs::rename(&staged, destination)
    }
}

fn copy_directory(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::create_dir(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_directory(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn directory_url(path: &Path) -> Result<Retained<NSURL>, VisionGrepError> {
    NSURL::from_directory_path(path).ok_or_else(|| VisionGrepError::CoreMlPath {
        path: path.to_owned(),
    })
}

fn load_model(path: &Path) -> Result<Retained<MLModel>, VisionGrepError> {
    let url = directory_url(path)?;
    // SAFETY: The private configuration and file URL live through synchronous loading.
    unsafe {
        let config = MLModelConfiguration::new();
        config.setComputeUnits(MLComputeUnits::All);
        MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
    }
    .map_err(|error| VisionGrepError::CoreMlLoad {
        path: path.to_owned(),
        domain: error.domain().to_string(),
        code: error.code(),
        description: error.localizedDescription().to_string(),
    })
}

impl VisionSession {
    pub(crate) fn load(paths: &ModelPaths) -> Result<Self, VisionGrepError> {
        let package = &paths.vision_model;
        let cache = compiled_path(package);
        if let Some(session) = Self::cached(&cache) {
            return Ok(session);
        }
        let lock = cache
            .parent()
            .and_then(|parent| fs::create_dir_all(parent).ok())
            .and_then(|()| CacheBuildLock::acquire(&cache.with_extension("lock")));
        if lock.is_some() && cache.is_dir() {
            if let Some(session) = Self::cached(&cache) {
                return Ok(session);
            }
            // A partial or stale compiled model cannot be reused.
            let _ = fs::remove_dir_all(&cache);
        }
        let temp = Compilation::build(package)?;
        if lock.is_some()
            && temp.persist(&cache).is_ok()
            && let Some(session) = Self::cached(&cache)
        {
            return Ok(session);
        }
        let model = load_model(&temp.0)?;
        Ok(Self {
            model,
            path: temp.0.clone(),
            _temporary: Some(temp),
        })
    }

    fn cached(path: &Path) -> Option<Self> {
        if !path.is_dir() {
            return None;
        }
        let model = load_model(path).ok()?;
        Some(Self {
            model,
            path: path.to_owned(),
            _temporary: None,
        })
    }

    pub(crate) fn run_batch(
        &mut self,
        input: &Array4<f32>,
    ) -> Result<Vec<Vec<f32>>, VisionGrepError> {
        let (count, channels, height, width) = input.dim();
        if count == 0 || (channels, height, width) != (3, SIDE, SIDE) {
            return Err(VisionGrepError::CoreMlTensor {
                reason: "expected a nonempty batch of RGB 256x256 tensors",
            });
        }
        let mut output = Vec::with_capacity(count);
        for batch in batches(input) {
            autoreleasepool(|_| self.predict(&batch.pixels, batch.rows, &mut output))?;
        }
        Ok(output)
    }

    fn predict(
        &self,
        pixels: &[f32],
        rows: usize,
        output: &mut Vec<Vec<f32>>,
    ) -> Result<(), VisionGrepError> {
        if pixels.len() != BATCH * PIXELS {
            return Err(VisionGrepError::CoreMlTensor {
                reason: "input buffer must hold exactly eight images",
            });
        }
        let failed = |error: Retained<NSError>| VisionGrepError::CoreMlPrediction {
            path: self.path.clone(),
            domain: error.domain().to_string(),
            code: error.code(),
            description: error.localizedDescription().to_string(),
        };
        let shape = numbers(&[BATCH, 3, SIDE, SIDE]);
        let strides = numbers(&[PIXELS, SIDE * SIDE, SIDE, 1]);
        // SAFETY: The checked full chunk or padded allocation contains exactly
        // BATCH*PIXELS contiguous initialized f32s. Core ML only reads them during
        // synchronous prediction. No deallocator or feature escapes this call.
        let array = unsafe {
            MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
                MLMultiArray::alloc(),
                NonNull::from(pixels).cast(),
                &shape,
                MLMultiArrayDataType::Float32,
                &strides,
                None,
            )
        }
        .map_err(failed)?;
        // SAFETY: The array remains live for the feature's entire use.
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
        let key = NSString::from_str("pixels");
        let features = NSDictionary::<NSString, AnyObject>::from_retained_objects(
            &[&*key],
            &[Retained::into_super(Retained::into_super(value))],
        );
        // SAFETY: The dictionary contains one NSString to MLFeatureValue mapping.
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &features,
            )
        }
        .map_err(failed)?;
        let provider = ProtocolObject::<dyn MLFeatureProvider>::from_ref(&*provider);
        // SAFETY: The model and input provider are retained for this synchronous call.
        let prediction =
            unsafe { self.model.predictionFromFeatures_error(provider) }.map_err(failed)?;
        // SAFETY: The retained result owns its features. Both optional lookups are checked.
        let result = unsafe {
            prediction
                .featureValueForName(&NSString::from_str("embedding"))
                .and_then(|v| v.multiArrayValue())
        }
        .ok_or(VisionGrepError::MissingModelOutput)?;
        read_output(&result, rows, output)
    }
}

struct Batch<'a> {
    pixels: Cow<'a, [f32]>,
    rows: usize,
}

fn batches(input: &Array4<f32>) -> impl Iterator<Item = Batch<'_>> {
    input.axis_chunks_iter(Axis(0), BATCH).map(|chunk| {
        let rows = chunk.len_of(Axis(0));
        if rows == BATCH
            && let Some(slice) = chunk.to_slice()
        {
            return Batch {
                pixels: Cow::Borrowed(slice),
                rows,
            };
        }
        let mut values = Vec::with_capacity(BATCH * PIXELS);
        values.extend(chunk.iter().copied());
        values.resize(BATCH * PIXELS, 0.);
        Batch {
            pixels: Cow::Owned(values),
            rows,
        }
    })
}

fn numbers(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let values: Vec<_> = values.iter().copied().map(NSNumber::new_usize).collect();
    NSArray::from_retained_slice(&values)
}

fn read_output(
    array: &MLMultiArray,
    rows: usize,
    output: &mut Vec<Vec<f32>>,
) -> Result<(), VisionGrepError> {
    // SAFETY: Metadata accessors on a retained, immutable prediction result.
    let (shape, strides, dtype) = unsafe { (array.shape(), array.strides(), array.dataType()) };
    let shape: Vec<_> = shape.iter().map(|n| n.as_usize()).collect();
    super::check_output_shape(&shape, BATCH)?;
    if dtype != MLMultiArrayDataType::Float32
        || !strides.iter().map(|n| n.as_usize()).eq([EMBEDDING_DIM, 1])
    {
        return Err(VisionGrepError::CoreMlTensor {
            reason: "expected contiguous float32 embeddings",
        });
    }
    let result = Cell::new(None);
    let read = StackBlock::new(|ptr: NonNull<c_void>, size: isize| {
        let len = BATCH * EMBEDDING_DIM;
        if usize::try_from(size).is_ok_and(|bytes| bytes >= len * size_of::<f32>())
            && ptr.cast::<f32>().as_ptr().is_aligned()
        {
            // SAFETY: Checked type, strides, alignment and byte length above. The
            // buffer is read-only and valid only inside this callback, so copy out.
            let values = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>().as_ptr(), len) };
            result.set(Some(
                super::embeddings(values).take(rows).collect::<Vec<_>>(),
            ));
        }
    });
    // SAFETY: Core ML calls the block synchronously while the array is retained.
    unsafe { array.getBytesWithHandler(&read) };
    output.extend(result.take().ok_or(VisionGrepError::CoreMlTensor {
        reason: "invalid prediction buffer",
    })?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_batches_borrow_and_partial_batches_zero_pad() {
        let input = Array4::ones((9, 3, SIDE, SIDE));
        let mut chunks = batches(&input);
        let full = chunks.next().unwrap();
        assert_eq!(full.rows, 8);
        assert_eq!(full.pixels.as_ptr(), input.as_ptr());
        let tail = chunks.next().unwrap();
        assert_eq!(tail.rows, 1);
        assert_eq!(tail.pixels.len(), 8 * PIXELS);
        assert!(tail.pixels[..PIXELS].iter().all(|&v| v == 1.));
        assert!(tail.pixels[PIXELS..].iter().all(|&v| v == 0.));
        assert!(chunks.next().is_none());
    }

    #[test]
    fn strided_batches_copy_in_logical_order() {
        let input = Array4::from_shape_fn((8, 3, SIDE, SIDE), |(_, _, y, _)| y as f32)
            .permuted_axes([0, 1, 3, 2]);
        let batch = batches(&input).next().unwrap();
        assert!(matches!(batch.pixels, Cow::Owned(_)));
        assert!(batch.pixels.iter().eq(input.iter()));
    }

    #[test]
    fn persist_publishes_once_and_preserves_the_temporary_source() {
        let root = tempfile::tempdir().unwrap();
        let temp = Compilation(root.path().join("build.mlmodelc"));
        let destination = root.path().join("cached.mlmodelc");
        fs::create_dir_all(temp.0.join("weights")).unwrap();
        let file = temp.0.join("weights/data");
        fs::write(&file, b"original").unwrap();
        temp.persist(&destination).unwrap();
        fs::write(&file, b"changed").unwrap();
        assert_eq!(
            temp.persist(&destination).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            fs::read(destination.join("weights/data")).unwrap(),
            b"original"
        );
        assert_eq!(fs::read(file).unwrap(), b"changed");
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 2);
    }

    /// A batched image must match the same image run alone. The Neural Engine gives bit-identical
    /// rows, but CPU and GPU fallbacks (as on CI runners without a Neural Engine) may round
    /// differently by batch position, so compare with a tolerance far tighter than the gap
    /// between distinct test images.
    #[test]
    fn embeddings_are_independent_of_position_and_padding() {
        const SAME_IMAGE: f32 = 0.9999;
        const DISTINCT_IMAGES: f32 = 0.99;

        let paths = crate::model::model_paths().unwrap();
        let mut model = VisionSession::load(&paths).unwrap();
        // Each image has its own stripe frequencies, so a swapped or leaked row is obvious.
        let input = Array4::from_shape_fn((16, 3, SIDE, SIDE), |(i, c, y, x)| {
            ((x * (i + 1) + y * (16 - i) + c * 37 * i) % 64) as f32 / 32. - 1.
        });
        let expected: Vec<_> = input
            .axis_iter(Axis(0))
            .map(|row| model.run(&row.insert_axis(Axis(0)).to_owned()).unwrap())
            .collect();
        for (i, left) in expected.iter().enumerate() {
            for right in &expected[i + 1..] {
                assert!(cosine(left, right) < DISTINCT_IMAGES);
            }
        }

        for n in [1, 8, 9, 16] {
            let mut batch = input
                .slice_axis(Axis(0), ndarray::Slice::from(..n))
                .to_owned();
            batch.invert_axis(Axis(0));
            let embeddings = model.run_batch(&batch).unwrap();
            assert_eq!(embeddings.len(), n);
            for (actual, expected) in embeddings.iter().zip(expected[..n].iter().rev()) {
                let similarity = cosine(actual, expected);
                assert!(
                    similarity >= SAME_IMAGE,
                    "batch of {n}: cosine {similarity}"
                );
            }
        }
    }

    fn cosine(left: &[f32], right: &[f32]) -> f32 {
        let dot: f32 = left.iter().zip(right).map(|(l, r)| l * r).sum();
        let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
        dot / (norm(left) * norm(right))
    }
}
