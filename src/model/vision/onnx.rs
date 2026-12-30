use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;

use crate::error::VisionGrepError;
use crate::model::{ModelPaths, artifacts::VISION_MODEL_SHA256, load_session};

pub(crate) const EXECUTION_PROVIDER: &str = "cpu";

pub(crate) struct VisionSession {
    session: Session,
}

impl VisionSession {
    pub(crate) fn load(paths: &ModelPaths) -> Result<Self, VisionGrepError> {
        Ok(Self {
            session: load_session(&paths.vision_model, VISION_MODEL_SHA256)?,
        })
    }

    pub(crate) fn run_batch(
        &mut self,
        input: &Array4<f32>,
    ) -> Result<Vec<Vec<f32>>, VisionGrepError> {
        let batch_size = input.shape()[0];
        let input = TensorRef::from_array_view(input)?;
        let outputs = self.session.run(ort::inputs![input])?;
        let value = outputs
            .values()
            .next()
            .ok_or(VisionGrepError::MissingModelOutput)?;
        let output = value.try_extract_array::<f32>()?;
        super::check_output_shape(output.shape(), batch_size)?;
        let owned;
        let values = match output.as_slice() {
            Some(slice) => slice,
            None => {
                owned = output.iter().copied().collect::<Vec<_>>();
                &owned
            }
        };
        Ok(super::embeddings(values).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::IMAGE_SIZE_USIZE;
    use ort::value::ValueType;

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
}
