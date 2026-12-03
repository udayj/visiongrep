use std::path::Path;
use std::thread;

use ndarray::{Array2, Array4};
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use tokenizers::TruncationParams;

use super::artifacts::{ModelPaths, VISION_MODEL_SHA256};
use super::graph_cache;
use crate::embedding::EMBEDDING_DIM;
use crate::error::VisionGrepError;
use crate::timing::{Phase, TimingRecorder};

const TEXT_TOKENS: usize = 77;
const PAD_TOKEN_ID: i64 = 0;

pub(crate) struct VisionSession {
    session: Session,
}

pub(crate) struct TextSession {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    sequence: SequenceLength,
}

/// The token sequence length a text model accepts, as declared by its input shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SequenceLength {
    /// The model takes exactly the full context, padded with zeros after end-of-text.
    Full,
    /// The model takes the tokens up to and including end-of-text, without padding.
    ///
    /// The text tower's attention mask is causal, so tokens up to end-of-text never attend to
    /// padding and dropping it leaves the pooled end-of-text embedding unchanged.
    UpToEndOfText,
}

impl SequenceLength {
    fn from_input_shape(shape: &[i64]) -> Result<Self, VisionGrepError> {
        match shape {
            [_, -1] => Ok(Self::UpToEndOfText),
            [_, length] if usize::try_from(*length) == Ok(TEXT_TOKENS) => Ok(Self::Full),
            _ => Err(VisionGrepError::UnsupportedTextModelInput {
                actual: shape.to_vec(),
            }),
        }
    }

    /// Builds the model input from unpadded token IDs that end with end-of-text.
    fn input_ids(self, ids: &[u32]) -> Array2<i64> {
        let length = match self {
            Self::Full => TEXT_TOKENS.max(ids.len()),
            Self::UpToEndOfText => ids.len(),
        };
        let mut input = Array2::from_elem((1, length), PAD_TOKEN_ID);
        for (slot, id) in input.iter_mut().zip(ids) {
            *slot = i64::from(*id);
        }
        input
    }
}

impl VisionSession {
    pub(crate) fn load(paths: &ModelPaths) -> Result<Self, VisionGrepError> {
        Ok(Self {
            session: load_session(&paths.vision_model, VISION_MODEL_SHA256)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn run(&mut self, input: &Array4<f32>) -> Result<Vec<f32>, VisionGrepError> {
        let mut embeddings = self.run_batch(input)?;
        if embeddings.len() != 1 {
            return Err(VisionGrepError::UnexpectedModelOutputShape {
                expected: vec![1, EMBEDDING_DIM],
                actual: vec![embeddings.len(), EMBEDDING_DIM],
            });
        }
        Ok(embeddings.remove(0))
    }

    pub(crate) fn run_batch(
        &mut self,
        input: &Array4<f32>,
    ) -> Result<Vec<Vec<f32>>, VisionGrepError> {
        let batch_size = input.shape()[0];
        let input = TensorRef::from_array_view(input)?;
        let outputs = self.session.run(ort::inputs![input])?;
        extract_embeddings(&outputs, batch_size)
    }
}

impl TextSession {
    pub(crate) fn load(paths: &ModelPaths) -> Result<Self, VisionGrepError> {
        require_file(&paths.text_model)?;
        require_file(&paths.tokenizer)?;

        thread::scope(|scope| {
            let tokenizer = thread::Builder::new()
                .spawn_scoped(scope, || tokenizers::Tokenizer::from_file(&paths.tokenizer))?;
            let session = load_session(&paths.text_model, paths.text_source.cache_identity());
            // Handle a tokenizer panic explicitly even when session construction failed.
            let tokenizer = tokenizer.join();

            let session = session?;
            let sequence = text_sequence_length(&session)?;
            let tokenizer = tokenizer
                .map_err(|_| VisionGrepError::TextModelLoadThreadPanicked)?
                .map_err(|source| VisionGrepError::TokenizerLoad {
                    path: paths.tokenizer.clone(),
                    source,
                })?;
            Ok(Self {
                session,
                tokenizer,
                sequence,
            })
        })
    }

    /// Tokenizes to the sequence length the model declares and performs one text inference.
    pub(crate) fn run(
        &mut self,
        query: &str,
        timing: &mut TimingRecorder,
    ) -> Result<Vec<f32>, VisionGrepError> {
        let tokenization_started = timing.start();
        let ids = tokenize(query, &mut self.tokenizer)?;
        let input_ids = self.sequence.input_ids(&ids);
        timing.record(Phase::TextTokenization, tokenization_started);
        let input_ids = TensorRef::from_array_view(&input_ids)?;
        let inference_started = timing.start();
        let outputs = self.session.run(ort::inputs![input_ids])?;
        let mut embeddings = extract_embeddings(&outputs, 1)?;
        let embedding = embeddings.remove(0);
        timing.record(Phase::TextInference, inference_started);
        Ok(embedding)
    }
}

/// Returns the query's token IDs, truncated to the context and ending with end-of-text.
fn tokenize(
    query: &str,
    tokenizer: &mut tokenizers::Tokenizer,
) -> Result<Vec<u32>, VisionGrepError> {
    configure_tokenizer(tokenizer).map_err(|source| VisionGrepError::TokenizerEncode {
        query: query.to_owned(),
        source,
    })?;

    let encoding =
        tokenizer
            .encode(query, true)
            .map_err(|source| VisionGrepError::TokenizerEncode {
                query: query.to_owned(),
                source,
            })?;
    Ok(encoding.get_ids().to_vec())
}

fn configure_tokenizer(tokenizer: &mut tokenizers::Tokenizer) -> Result<(), tokenizers::Error> {
    // Padding is added per model by `SequenceLength`. Truncation keeps the start and end tokens,
    // so a long query still ends with end-of-text, which the model pools at as the highest ID.
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: TEXT_TOKENS,
            ..TruncationParams::default()
        }))
        .map(|_| ())
}

fn text_sequence_length(session: &Session) -> Result<SequenceLength, VisionGrepError> {
    let input = session
        .inputs()
        .first()
        .ok_or(VisionGrepError::UnsupportedTextModelInput { actual: Vec::new() })?;
    match input.dtype() {
        ValueType::Tensor { shape, .. } => SequenceLength::from_input_shape(shape),
        _ => Err(VisionGrepError::UnsupportedTextModelInput { actual: Vec::new() }),
    }
}

fn extract_embeddings(
    outputs: &ort::session::SessionOutputs<'_>,
    batch_size: usize,
) -> Result<Vec<Vec<f32>>, VisionGrepError> {
    let output_value = outputs
        .values()
        .next()
        .ok_or(VisionGrepError::MissingModelOutput)?;
    let output = output_value.try_extract_array::<f32>()?;
    if output.shape() != [batch_size, EMBEDDING_DIM] {
        return Err(VisionGrepError::UnexpectedModelOutputShape {
            expected: vec![batch_size, EMBEDDING_DIM],
            actual: output.shape().to_vec(),
        });
    }
    let values = output.iter().copied().collect::<Vec<_>>();
    let (embeddings, _) = values.as_chunks::<EMBEDDING_DIM>();
    Ok(embeddings
        .iter()
        .map(|embedding| embedding.to_vec())
        .collect())
}

/// Creates an optimized ONNX Runtime session for one model artifact.
///
/// Session ownership stays with the typed vision or text wrapper so runtime resources are released
/// through ordinary RAII and are never hidden in global state.
fn load_session(path: &Path, model_identity: &str) -> Result<Session, VisionGrepError> {
    require_file(path)?;
    graph_cache::load_session(path, model_identity)
}

fn require_file(path: &Path) -> Result<(), VisionGrepError> {
    if path.exists() {
        Ok(())
    } else {
        Err(VisionGrepError::ModelMissing {
            path: path.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use ort::value::ValueType;
    use serde::Deserialize;
    use tokenizers::{Tokenizer, models::bpe::BPE};

    use super::*;
    use crate::embedding::IMAGE_SIZE_USIZE;

    const GOLDEN_VECTORS: &str = include_str!("../../tests/fixtures/datacomp_golden.json");

    #[derive(Deserialize)]
    struct GoldenFixture {
        contract: GoldenContract,
        reference: String,
        queries: Vec<GoldenCase>,
    }

    #[derive(Deserialize)]
    struct GoldenContract {
        openclip_revision: String,
        rclip_model_revision: String,
        textual_onnx_sha256: String,
        tokenizer_sha256: String,
    }

    #[derive(Deserialize)]
    struct GoldenCase {
        query: String,
        token_ids: Vec<i64>,
        embedding_le_hex: String,
    }

    fn decode_hex(value: &str) -> Vec<u8> {
        assert_eq!(value.len() % 2, 0);
        let (pairs, _) = value.as_bytes().as_chunks::<2>();
        pairs
            .iter()
            .map(|pair| {
                let pair = std::str::from_utf8(pair).unwrap();
                u8::from_str_radix(pair, 16).unwrap()
            })
            .collect()
    }

    const START_OF_TEXT: u32 = 49406;
    const END_OF_TEXT: u32 = 49407;

    fn pinned_tokenizer() -> Tokenizer {
        let paths = crate::model::model_paths().unwrap();
        Tokenizer::from_file(paths.tokenizer).unwrap()
    }

    #[test]
    fn tokenizer_truncates_to_the_context_without_padding() {
        let mut tokenizer = Tokenizer::new(BPE::default());

        configure_tokenizer(&mut tokenizer).unwrap();

        assert!(tokenizer.get_padding().is_none());
        assert_eq!(tokenizer.get_truncation().unwrap().max_length, TEXT_TOKENS);
    }

    #[test]
    fn sequence_length_follows_the_declared_input_shape() {
        let cases: [(&[i64], Option<SequenceLength>); 6] = [
            (&[-1, -1], Some(SequenceLength::UpToEndOfText)),
            (&[1, -1], Some(SequenceLength::UpToEndOfText)),
            (&[-1, 77], Some(SequenceLength::Full)),
            (&[1, 77], Some(SequenceLength::Full)),
            (&[-1, 32], None),
            (&[-1], None),
        ];
        for (shape, expected) in cases {
            let actual = SequenceLength::from_input_shape(shape);
            match expected {
                Some(expected) => assert_eq!(actual.unwrap(), expected, "{shape:?}"),
                None => assert!(
                    matches!(
                        actual,
                        Err(VisionGrepError::UnsupportedTextModelInput { .. })
                    ),
                    "{shape:?}"
                ),
            }
        }
    }

    #[test]
    fn input_ids_pad_full_models_and_keep_end_of_text_inputs_unpadded() {
        let ids = [START_OF_TEXT, 320, 1929, END_OF_TEXT];

        let full = SequenceLength::Full.input_ids(&ids);
        assert_eq!(full.shape(), [1, TEXT_TOKENS]);
        assert_eq!(full.as_slice().unwrap()[..4], [49406, 320, 1929, 49407]);
        assert!(full.iter().skip(4).all(|id| *id == PAD_TOKEN_ID));

        let trimmed = SequenceLength::UpToEndOfText.input_ids(&ids);
        assert_eq!(trimmed.shape(), [1, 4]);
        assert_eq!(trimmed.as_slice().unwrap(), [49406, 320, 1929, 49407]);
    }

    #[test]
    fn empty_query_is_start_and_end_of_text() {
        let ids = tokenize("", &mut pinned_tokenizer()).unwrap();

        assert_eq!(ids, [START_OF_TEXT, END_OF_TEXT]);
        assert_eq!(
            SequenceLength::UpToEndOfText.input_ids(&ids).shape(),
            [1, 2]
        );
        assert_eq!(
            SequenceLength::Full.input_ids(&ids).shape(),
            [1, TEXT_TOKENS]
        );
    }

    #[test]
    fn long_query_is_truncated_to_the_context_and_ends_with_end_of_text() {
        let query = "a crowded harbour full of colourful boats ".repeat(20);

        let ids = tokenize(&query, &mut pinned_tokenizer()).unwrap();

        assert_eq!(ids.len(), TEXT_TOKENS);
        assert_eq!(ids.first(), Some(&START_OF_TEXT));
        assert_eq!(ids.last(), Some(&END_OF_TEXT));
        for sequence in [SequenceLength::Full, SequenceLength::UpToEndOfText] {
            assert_eq!(
                sequence.input_ids(&ids).as_slice().unwrap(),
                ids.iter().map(|id| i64::from(*id)).collect::<Vec<_>>()
            );
        }
    }

    /// The current encoder declares a dynamic batch dimension, which is required before the
    /// indexing pipeline may concatenate preprocessed image tensors.
    #[test]
    fn vision_model_contract_supports_dynamic_batches() {
        let paths = crate::model::model_paths().unwrap();
        let mut session = VisionSession::load(&paths).unwrap();
        let input = session.session.inputs().first().unwrap();

        let ValueType::Tensor { shape, .. } = input.dtype() else {
            panic!("vision model input is not a tensor: {:?}", input.dtype());
        };
        assert_eq!(
            &shape[..],
            &[-1, 3, IMAGE_SIZE_USIZE as i64, IMAGE_SIZE_USIZE as i64]
        );

        let single = Array4::<f32>::zeros((1, 3, IMAGE_SIZE_USIZE, IMAGE_SIZE_USIZE));
        let batched = Array4::<f32>::zeros((2, 3, IMAGE_SIZE_USIZE, IMAGE_SIZE_USIZE));

        let expected = session.run(&single).unwrap();
        let actual = session.run_batch(&batched).unwrap();
        assert_eq!(actual.len(), 2);
        for embedding in actual {
            assert_eq!(embedding, expected);
        }
    }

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

    /// Uses shared installed artifacts and checked-in reference vectors without downloading.
    #[test]
    fn text_embeddings_match_openclip_golden_vectors() {
        let fixture: GoldenFixture = serde_json::from_str(GOLDEN_VECTORS).unwrap();
        assert_eq!(
            fixture.contract.openclip_revision,
            "4afec35ffe57a943d569ff7ee888061830164da8"
        );
        assert_eq!(
            fixture.contract.rclip_model_revision,
            "17b9d07433aad73f70d338d8a1c7a4cef83887e0"
        );
        assert_eq!(
            fixture.contract.textual_onnx_sha256,
            "ee267cd64f0f77362670ae0140476ed51ee8c5a761d41636e09997f2fdddcacc"
        );
        assert_eq!(
            fixture.contract.tokenizer_sha256,
            "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
        );
        assert!(fixture.reference.contains("open_clip_torch 3.3.0"));

        let paths = crate::model::model_paths().unwrap();
        let mut session = TextSession::load(&paths).unwrap();
        let mut timing = crate::timing::TimingRecorder::disabled(crate::model::timing_metadata());
        let mut report_maximum_error = 0.0_f32;
        let mut report_minimum_cosine = 1.0_f32;
        for case in fixture.queries {
            let actual_tokens = tokenize(&case.query, &mut session.tokenizer).unwrap();
            assert_eq!(actual_tokens.last(), Some(&END_OF_TEXT));
            let padded = SequenceLength::Full.input_ids(&actual_tokens);
            assert_eq!(padded.into_raw_vec_and_offset().0, case.token_ids);
            let actual =
                crate::embedding::embed_text(&case.query, &mut session, &mut timing).unwrap();
            let expected = crate::embedding::NormalizedEmbedding::from_le_bytes(&decode_hex(
                &case.embedding_le_hex,
            ))
            .unwrap();
            let maximum_error = actual
                .as_slice()
                .iter()
                .zip(expected.as_slice())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f32, f32::max);
            let cosine = actual.dot(&expected);
            report_maximum_error = report_maximum_error.max(maximum_error);
            report_minimum_cosine = report_minimum_cosine.min(cosine);

            assert!(
                maximum_error <= 1e-4,
                "query {:?} exceeded the reference tolerance: {maximum_error}",
                case.query
            );
            assert!(
                cosine >= 0.99999,
                "query {:?} fell below the reference cosine: {cosine}",
                case.query
            );
        }
        println!(
            "{}",
            serde_json::json!({
                "sequence_length": format!("{:?}", session.sequence),
                "maximum_absolute_error": report_maximum_error,
                "minimum_cosine": report_minimum_cosine,
                "token_ids_exact": true,
            })
        );
    }
}
