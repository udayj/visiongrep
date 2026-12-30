use crate::embedding::EMBEDDING_DIM;
use crate::error::VisionGrepError;

#[cfg(target_os = "macos")]
pub(in crate::model) use coreml::compiled_path;
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod coreml;
#[cfg(target_os = "macos")]
pub(crate) use coreml::{EXECUTION_PROVIDER, VisionSession};
#[cfg(not(target_os = "macos"))]
mod onnx;
#[cfg(not(target_os = "macos"))]
pub(crate) use onnx::{EXECUTION_PROVIDER, VisionSession};

fn check_output_shape(shape: &[usize], rows: usize) -> Result<(), VisionGrepError> {
    if shape != [rows, EMBEDDING_DIM] {
        return Err(VisionGrepError::UnexpectedModelOutputShape {
            expected: vec![rows, EMBEDDING_DIM],
            actual: shape.to_vec(),
        });
    }
    Ok(())
}

fn embeddings(values: &[f32]) -> impl Iterator<Item = Vec<f32>> + '_ {
    values
        .as_chunks::<EMBEDDING_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
}

#[cfg(test)]
impl VisionSession {
    pub(crate) fn run(
        &mut self,
        input: &ndarray::Array4<f32>,
    ) -> Result<Vec<f32>, VisionGrepError> {
        let mut embeddings = self.run_batch(input)?;
        if embeddings.len() != 1 {
            return Err(VisionGrepError::UnexpectedModelOutputShape {
                expected: vec![1, EMBEDDING_DIM],
                actual: vec![embeddings.len(), EMBEDDING_DIM],
            });
        }
        Ok(embeddings.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::IMAGE_SIZE_USIZE;
    use ndarray::Array4;
    use std::time::Instant;

    /// Measures the pinned encoder directly; run in release mode with immutable artifacts.
    #[test]
    #[ignore = "release benchmark requiring the pinned CLIP vision model"]
    fn vision_batch_size_matrix() {
        let paths = crate::model::model_paths().unwrap();
        let mut session = VisionSession::load(&paths).unwrap();
        let samples = std::env::var("VISIONGREP_BATCH_SAMPLES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5);
        assert!(samples > 0);

        let mut reports = Vec::new();
        for batch_size in [1, 2, 4, 8, 16] {
            let input = Array4::from_shape_fn(
                (batch_size, 3, IMAGE_SIZE_USIZE, IMAGE_SIZE_USIZE),
                |(_, c, y, x)| {
                    ((c * IMAGE_SIZE_USIZE * IMAGE_SIZE_USIZE + y * IMAGE_SIZE_USIZE + x) % 257)
                        as f32
                        / 128.0
                        - 1.0
                },
            );
            let expected = session.run_batch(&input).unwrap();
            assert_eq!(expected.len(), batch_size);
            assert!(expected.windows(2).all(|pair| pair[0] == pair[1]));

            let mut elapsed_ms = Vec::with_capacity(samples);
            for _ in 0..samples {
                let started = Instant::now();
                let actual = session.run_batch(&input).unwrap();
                elapsed_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(actual, expected);
            }
            elapsed_ms.sort_by(f64::total_cmp);
            let p95_index = ((samples as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(samples - 1);
            let median_ms = elapsed_ms[samples / 2];
            reports.push(serde_json::json!({
                "batch_size": batch_size,
                "samples": samples,
                "median_ms": median_ms,
                "p95_ms": elapsed_ms[p95_index],
                "median_images_per_second": batch_size as f64 * 1_000.0 / median_ms,
            }));
        }

        println!("{}", serde_json::to_string(&reports).unwrap());
    }
}
