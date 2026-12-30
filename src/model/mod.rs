mod artifacts;
mod compiled_cache;
mod graph_cache;
mod text;
mod vision;

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, TryLockError};

use artifacts::ModelPaths;
pub(crate) use artifacts::{
    ArtifactEvent, ArtifactVerification, cache_dir, embedding_contract, model_paths,
    timing_metadata,
};
use ort::session::Session;
pub(crate) use text::TextSession;
pub(crate) use vision::{EXECUTION_PROVIDER, VisionSession};

use crate::embedding::NormalizedEmbedding;
use crate::error::VisionGrepError;
use crate::timing::{ModelSessionStates, Phase, SessionState, TimingRecorder};

/// Creates an optimized ONNX Runtime session for one model artifact.
///
/// Session ownership stays with the typed vision or text wrapper so runtime resources are released
/// through ordinary RAII and are never hidden in global state.
fn load_session(path: &Path, model_sha256: &str) -> Result<Session, VisionGrepError> {
    require_file(path)?;
    graph_cache::load_session(path, model_sha256)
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

const QUERY_CACHE_CAPACITY: usize = 1024;

#[derive(Default)]
struct QueryEmbeddingCache {
    embeddings: HashMap<String, NormalizedEmbedding>,
    insertion_order: VecDeque<String>,
}

impl QueryEmbeddingCache {
    fn insert(&mut self, text: &str, embedding: &NormalizedEmbedding) {
        if let Some(cached) = self.embeddings.get_mut(text) {
            cached.clone_from(embedding);
            return;
        }
        if self.embeddings.len() == QUERY_CACHE_CAPACITY
            && let Some(oldest) = self.insertion_order.pop_front()
        {
            self.embeddings.remove(&oldest);
        }
        self.embeddings.insert(text.to_owned(), embedding.clone());
        self.insertion_order.push_back(text.to_owned());
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SessionLifetime {
    Search,
    Process,
}

/// Loads model resources on demand and owns them for the requested lifetime.
pub(crate) struct Models {
    verification: ArtifactVerification,
    // When both are needed, acquire the index file lock before either model lock.
    vision: Mutex<Option<VisionSession>>,
    text: Mutex<Option<TextSession>>,
    // A server's text model stays fixed for the life of the process.
    query_cache: Mutex<QueryEmbeddingCache>,
    lifetime: SessionLifetime,
}

impl Models {
    pub(crate) fn new(verification: ArtifactVerification) -> Self {
        Self::with_lifetime(verification, SessionLifetime::Search)
    }

    pub(crate) fn with_lifetime(
        verification: ArtifactVerification,
        lifetime: SessionLifetime,
    ) -> Self {
        Self {
            verification,
            vision: Mutex::new(None),
            text: Mutex::new(None),
            query_cache: Mutex::default(),
            lifetime,
        }
    }

    pub(crate) fn cached_query_embedding(&self, text: &str) -> Option<NormalizedEmbedding> {
        self.query_cache.lock().ok()?.embeddings.get(text).cloned()
    }

    pub(crate) fn remember_query_embedding(&self, text: &str, embedding: &NormalizedEmbedding) {
        if let Ok(mut cache) = self.query_cache.lock() {
            cache.insert(text, embedding);
        }
    }

    /// Preloads the text session when both artifacts match their verification manifests.
    pub(crate) fn preload_text(&self) {
        let Ok(model_dir) = artifacts::model_dir() else {
            return;
        };
        let paths = ModelPaths::in_dir(&model_dir);
        self.preload_text_at(&paths);
    }

    fn preload_text_at(&self, paths: &ModelPaths) {
        let Ok(mut text) = self.text.lock() else {
            return;
        };
        if text.is_some() {
            return;
        }

        if !matches!(artifacts::text_artifacts_verified(paths), Ok(true)) {
            return;
        }

        let mut timing = TimingRecorder::new(false, timing_metadata());
        *text = load_text_session(paths, &mut timing).ok();
    }

    /// Reports which sessions are loaded without waiting for a session in use.
    pub(crate) fn session_states(&self) -> ModelSessionStates {
        ModelSessionStates {
            text: session_state(&self.text),
            vision: session_state(&self.vision),
        }
    }

    /// Reuses the vision session across corpus ingestion and query-image inference.
    pub(crate) fn with_vision<T>(
        &self,
        on_event: &mut impl FnMut(ArtifactEvent),
        timing: &mut TimingRecorder,
        run: impl FnOnce(&mut VisionSession, &mut TimingRecorder) -> Result<T, VisionGrepError>,
    ) -> Result<T, VisionGrepError> {
        let mut vision = lock_session(&self.vision, "vision", timing)?;
        let session = match vision.as_mut() {
            Some(session) => session,
            None => {
                let paths = model_paths()?;
                artifacts::ensure_vision_artifacts(&paths, on_event, timing, self.verification)?;
                let started = timing.start();
                let session = VisionSession::load(&paths)?;
                timing.record(Phase::ModelSessionConstruction, started);
                vision.insert(session)
            }
        };
        run(session, timing)
    }

    /// One-shot searches release vision resources before text inference to bound peak memory.
    /// Persistent searches retain both sessions for later requests.
    pub(crate) fn with_text<T>(
        &self,
        on_event: &mut impl FnMut(ArtifactEvent),
        timing: &mut TimingRecorder,
        run: impl FnOnce(&mut TextSession, &mut TimingRecorder) -> Result<T, VisionGrepError>,
    ) -> Result<T, VisionGrepError> {
        if let SessionLifetime::Search = self.lifetime {
            *lock_session(&self.vision, "vision", timing)? = None;
        }
        let mut text = lock_session(&self.text, "text", timing)?;
        let session = match text.as_mut() {
            Some(session) => session,
            None => {
                let paths = model_paths()?;
                artifacts::ensure_text_artifacts(&paths, on_event, timing, self.verification)?;
                text.insert(load_text_session(&paths, timing)?)
            }
        };
        run(session, timing)
    }
}

fn lock_session<'a, T>(
    session: &'a Mutex<Option<T>>,
    model: &'static str,
    timing: &mut TimingRecorder,
) -> Result<MutexGuard<'a, Option<T>>, VisionGrepError> {
    let started = timing.start();
    let guard = session
        .lock()
        .map_err(|_| VisionGrepError::ModelSessionPoisoned { model })?;
    timing.record(Phase::ModelLockWait, started);
    Ok(guard)
}

fn session_state<T>(session: &Mutex<Option<T>>) -> SessionState {
    match session.try_lock() {
        Ok(session) => loaded_state(&session),
        Err(TryLockError::Poisoned(poisoned)) => loaded_state(&poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => SessionState::Busy,
    }
}

fn loaded_state<T>(session: &Option<T>) -> SessionState {
    match session {
        Some(_) => SessionState::Loaded,
        None => SessionState::Unloaded,
    }
}

fn load_text_session(
    paths: &ModelPaths,
    timing: &mut TimingRecorder,
) -> Result<TextSession, VisionGrepError> {
    let started = timing.start();
    let session = TextSession::load(paths)?;
    timing.record(Phase::ModelSessionConstruction, started);
    Ok(session)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn query_cache_evicts_in_insertion_order_and_keeps_one_entry_per_key() {
        let mut cache = QueryEmbeddingCache::default();
        let embedding =
            NormalizedEmbedding::from_model_output(vec![1.0; crate::embedding::EMBEDDING_DIM])
                .unwrap();

        assert!(!cache.embeddings.contains_key("oldest"));
        cache.insert("oldest", &embedding);
        assert_eq!(cache.embeddings.get("oldest"), Some(&embedding));
        for query in 1..QUERY_CACHE_CAPACITY {
            cache.insert(&query.to_string(), &embedding);
        }

        cache.insert("oldest", &embedding);
        assert_eq!(cache.embeddings.len(), QUERY_CACHE_CAPACITY);
        assert_eq!(cache.insertion_order.len(), QUERY_CACHE_CAPACITY);
        assert_eq!(cache.embeddings.get("oldest"), Some(&embedding));

        cache.insert("newest", &embedding);
        assert!(!cache.embeddings.contains_key("oldest"));
        assert_eq!(cache.embeddings.get("1"), Some(&embedding));
        assert_eq!(cache.embeddings.get("newest"), Some(&embedding));
        assert_eq!(cache.embeddings.len(), QUERY_CACHE_CAPACITY);
    }

    #[test]
    fn preload_text_skips_missing_or_unverified_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let paths = ModelPaths::in_dir(dir.path());
        let models = Models::with_lifetime(ArtifactVerification::Fast, SessionLifetime::Process);

        models.preload_text_at(&paths);
        assert!(models.text.lock().unwrap().is_none());
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());

        fs::write(&paths.text_model, b"not a model").unwrap();
        fs::write(&paths.tokenizer, b"not a tokenizer").unwrap();
        models.preload_text_at(&paths);
        assert!(models.text.lock().unwrap().is_none());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
        assert_eq!(fs::read(&paths.text_model).unwrap(), b"not a model");
        assert_eq!(fs::read(&paths.tokenizer).unwrap(), b"not a tokenizer");
    }
}
