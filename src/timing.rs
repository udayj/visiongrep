use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::VisionGrepError;

const TIMING_SCHEMA_VERSION: u32 = 1;

#[derive(Debug)]
pub(crate) enum TimingDestination {
    Stderr,
    File(PathBuf),
}

impl TimingDestination {
    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        path.map_or(Self::Stderr, Self::File)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Phase {
    /// Connecting to the shared server, including starting it when no server is listening.
    ServerConnection,
    /// Client round trip not spent handling the request on the server: request and response
    /// encoding, socket transfer, and server-side request decoding.
    SocketTransport,
    PathValidationCanonicalization,
    RecursiveDiscoveryMetadata,
    /// Waiting for the per-index file lock that serializes requests on one index.
    IndexLockWait,
    IndexOpenSchemaInitialization,
    StaleEntryReconciliation,
    ChangedMissingImageDetection,
    ArtifactValidation,
    ArtifactDownload,
    /// Waiting for a model session held by a concurrent request or the server's preload.
    ModelLockWait,
    ModelSessionConstruction,
    ImageDecoding,
    ImagePreprocessing,
    VisionInference,
    DatabaseWrites,
    TextTokenization,
    TextInference,
    QueryCacheLookup,
    QueryCacheWrite,
    CachedVectorLoadingDeserialization,
    SimilarityScoring,
    TopKSelection,
    /// Replacing the active index with a database rebuilt by `--reindex`.
    IndexInstallation,
    /// Closing the index after a search, which checkpoints its write-ahead log.
    IndexClose,
    OutputSerialization,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CacheState {
    NotApplicable,
    Absent,
    Hit,
    MemoryHit,
    Miss,
    Changed,
    Reindexed,
}

/// Which process ran the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ExecutionMode {
    InProcess,
    SharedServer,
}

/// A model session's state when a search started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionState {
    Unloaded,
    Loaded,
    /// Another request or the server's startup preload held the session.
    Busy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ModelSessionStates {
    pub(crate) text: SessionState,
    pub(crate) vision: SessionState,
}

#[derive(Debug, Serialize)]
struct ExecutionMetadata {
    mode: ExecutionMode,
    model_sessions: ModelSessionStates,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ModelMetadata {
    pub(crate) contract: &'static str,
    pub(crate) vision_revision: &'static str,
    pub(crate) vision_sha256: &'static str,
    pub(crate) text_revision: &'static str,
    pub(crate) text_sha256: &'static str,
    pub(crate) tokenizer_revision: &'static str,
    pub(crate) tokenizer_sha256: &'static str,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PhaseMeasurement {
    elapsed: Duration,
    invocations: u64,
}

/// Measurements taken by the shared server for one search, merged into the client's report.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ServedTiming {
    phases: BTreeMap<Phase, PhaseMeasurement>,
    wall: Duration,
    corpus_size: usize,
    query_cache_state: CacheState,
    index_cache_state: CacheState,
    model_sessions: ModelSessionStates,
}

#[derive(Debug, Serialize)]
struct PhaseReport {
    phase: Phase,
    elapsed_ms: f64,
    invocations: u64,
}

#[derive(Debug, Serialize)]
struct EnvironmentMetadata {
    commit: &'static str,
    model: ModelMetadata,
    os: &'static str,
    architecture: &'static str,
    logical_cpu_count: Option<usize>,
    total_memory_bytes: Option<u64>,
    onnx_runtime_version: &'static str,
    execution_provider: &'static str,
    build_profile: &'static str,
    corpus_size: usize,
    query_cache_state: CacheState,
    index_cache_state: CacheState,
    execution: ExecutionMetadata,
}

#[derive(Debug, Serialize)]
struct TimingReport {
    schema_version: u32,
    environment: EnvironmentMetadata,
    phases: Vec<PhaseReport>,
    total_wall_ms: f64,
}

pub(crate) struct TimingRecorder {
    enabled: bool,
    wall_started: Instant,
    total_wall: Option<Duration>,
    phases: BTreeMap<Phase, PhaseMeasurement>,
    environment: EnvironmentMetadata,
}

impl TimingRecorder {
    pub(crate) fn new(enabled: bool, model: ModelMetadata) -> Self {
        Self {
            enabled,
            wall_started: Instant::now(),
            total_wall: None,
            phases: BTreeMap::new(),
            environment: EnvironmentMetadata {
                commit: option_env!("VISIONGREP_BUILD_COMMIT")
                    .or(option_env!("GITHUB_SHA"))
                    .unwrap_or("unknown"),
                model,
                os: std::env::consts::OS,
                architecture: std::env::consts::ARCH,
                logical_cpu_count: std::thread::available_parallelism().ok().map(usize::from),
                // Read when the report is written: on macOS it spawns `sysctl`, which would
                // otherwise count toward the measured wall time.
                total_memory_bytes: None,
                onnx_runtime_version: "1.24.2",
                execution_provider: crate::model::EXECUTION_PROVIDER,
                build_profile: if cfg!(debug_assertions) {
                    "debug"
                } else {
                    "release"
                },
                corpus_size: 0,
                query_cache_state: CacheState::NotApplicable,
                index_cache_state: CacheState::NotApplicable,
                execution: ExecutionMetadata {
                    mode: ExecutionMode::InProcess,
                    model_sessions: ModelSessionStates {
                        text: SessionState::Unloaded,
                        vision: SessionState::Unloaded,
                    },
                },
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn disabled(model: ModelMetadata) -> Self {
        Self::new(false, model)
    }

    pub(crate) fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    pub(crate) fn record(&mut self, phase: Phase, started: Option<Instant>) {
        let Some(started) = started else {
            return;
        };

        let measurement = self.phases.entry(phase).or_default();
        measurement.elapsed += started.elapsed();
        measurement.invocations += 1;
    }

    pub(crate) fn record_duration(&mut self, phase: Phase, elapsed: Option<Duration>) {
        let Some(elapsed) = elapsed else {
            return;
        };

        let measurement = self.phases.entry(phase).or_default();
        measurement.elapsed += elapsed;
        measurement.invocations += 1;
    }

    pub(crate) fn set_model_sessions(&mut self, model_sessions: ModelSessionStates) {
        self.environment.execution.model_sessions = model_sessions;
    }

    /// Returns what this recorder measured so a client can report it, or `None` when disabled.
    pub(crate) fn into_served(self) -> Option<ServedTiming> {
        self.enabled.then(|| ServedTiming {
            phases: self.phases,
            wall: self.wall_started.elapsed(),
            corpus_size: self.environment.corpus_size,
            query_cache_state: self.environment.query_cache_state,
            index_cache_state: self.environment.index_cache_state,
            model_sessions: self.environment.execution.model_sessions,
        })
    }

    /// Adds a search served by the shared server.
    ///
    /// `round_trip` is the client's wait for the reply; the part the server did not spend
    /// handling the request is reported as socket transport.
    pub(crate) fn merge_served(&mut self, served: ServedTiming, round_trip: Duration) {
        if !self.enabled {
            return;
        }
        for (phase, served) in served.phases {
            // Saturate so a malformed reply cannot panic the client.
            let measurement = self.phases.entry(phase).or_default();
            measurement.elapsed = measurement.elapsed.saturating_add(served.elapsed);
            measurement.invocations = measurement.invocations.saturating_add(served.invocations);
        }
        self.record_duration(
            Phase::SocketTransport,
            Some(round_trip.saturating_sub(served.wall)),
        );
        self.environment.corpus_size = served.corpus_size;
        self.environment.query_cache_state = served.query_cache_state;
        self.environment.index_cache_state = served.index_cache_state;
        self.environment.execution = ExecutionMetadata {
            mode: ExecutionMode::SharedServer,
            model_sessions: served.model_sessions,
        };
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(test)]
    pub(crate) fn phase_invocations(&self, phase: Phase) -> u64 {
        self.phases
            .get(&phase)
            .map_or(0, |measurement| measurement.invocations)
    }

    pub(crate) fn set_corpus_size(&mut self, corpus_size: usize) {
        self.environment.corpus_size = corpus_size;
    }

    pub(crate) fn set_query_cache_state(&mut self, state: CacheState) {
        self.environment.query_cache_state = state;
    }

    pub(crate) fn set_index_cache_state(&mut self, state: CacheState) {
        self.environment.index_cache_state = state;
    }

    pub(crate) fn finish(&mut self) {
        if self.enabled {
            self.total_wall = Some(self.wall_started.elapsed());
        }
    }

    pub(crate) fn write(&self, destination: &TimingDestination) -> Result<(), VisionGrepError> {
        if !self.enabled {
            return Ok(());
        }

        match destination {
            TimingDestination::Stderr => {
                let stderr = io::stderr();
                let mut output = BufWriter::new(stderr.lock());
                self.write_to(&mut output)
            }
            TimingDestination::File(path) => {
                let file = File::create(path).map_err(|source| VisionGrepError::TimingFile {
                    operation: "creating",
                    path: path.clone(),
                    source,
                })?;
                let mut output = BufWriter::new(file);
                self.write_to(&mut output)
            }
        }
    }

    fn write_to(&self, output: &mut impl Write) -> Result<(), VisionGrepError> {
        if !self.enabled {
            return Ok(());
        }

        let phases = self
            .phases
            .iter()
            .map(|(phase, measurement)| PhaseReport {
                phase: *phase,
                elapsed_ms: milliseconds(measurement.elapsed),
                invocations: measurement.invocations,
            })
            .collect();
        let report = TimingReport {
            schema_version: TIMING_SCHEMA_VERSION,
            environment: EnvironmentMetadata {
                commit: self.environment.commit,
                model: self.environment.model.clone(),
                os: self.environment.os,
                architecture: self.environment.architecture,
                logical_cpu_count: self.environment.logical_cpu_count,
                total_memory_bytes: total_memory_bytes(),
                onnx_runtime_version: self.environment.onnx_runtime_version,
                execution_provider: self.environment.execution_provider,
                build_profile: self.environment.build_profile,
                corpus_size: self.environment.corpus_size,
                query_cache_state: self.environment.query_cache_state,
                index_cache_state: self.environment.index_cache_state,
                execution: ExecutionMetadata {
                    mode: self.environment.execution.mode,
                    model_sessions: self.environment.execution.model_sessions,
                },
            },
            phases,
            total_wall_ms: milliseconds(
                self.total_wall
                    .unwrap_or_else(|| self.wall_started.elapsed()),
            ),
        };

        serde_json::to_writer(&mut *output, &report)
            .map_err(|source| VisionGrepError::TimingSerialize { source })?;
        writeln!(output).map_err(|source| VisionGrepError::TimingFile {
            operation: "writing",
            path: PathBuf::from("<stderr or timing output>"),
            source,
        })?;
        output
            .flush()
            .map_err(|source| VisionGrepError::TimingFile {
                operation: "flushing",
                path: PathBuf::from("<stderr or timing output>"),
                source,
            })?;
        Ok(())
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn total_memory_bytes() -> Option<u64> {
    linux_total_memory_bytes().or_else(macos_total_memory_bytes)
}

fn linux_total_memory_bytes() -> Option<u64> {
    let memory = std::fs::read_to_string(Path::new("/proc/meminfo")).ok()?;
    let kilobytes = memory
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    kilobytes.checked_mul(1024)
}

fn macos_total_memory_bytes() -> Option<u64> {
    if std::env::consts::OS != "macos" {
        return None;
    }

    let output = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_metadata() -> ModelMetadata {
        ModelMetadata {
            contract: "test",
            vision_revision: "vision",
            vision_sha256: "a",
            text_revision: "text",
            text_sha256: "b",
            tokenizer_revision: "tokenizer",
            tokenizer_sha256: "c",
        }
    }

    #[test]
    fn disabled_timing_produces_no_output() {
        let timing = TimingRecorder::disabled(model_metadata());
        let mut output = Vec::new();

        timing.write_to(&mut output).unwrap();

        assert!(output.is_empty());
    }

    #[test]
    fn report_is_machine_readable_and_contains_cache_state() {
        let mut timing = TimingRecorder::new(true, model_metadata());
        let started = timing.start();
        timing.record(Phase::SimilarityScoring, started);
        timing.set_corpus_size(42);
        timing.set_query_cache_state(CacheState::MemoryHit);
        timing.finish();
        let mut output = Vec::new();

        timing.write_to(&mut output).unwrap();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["environment"]["corpus_size"], 42);
        assert_eq!(report["environment"]["query_cache_state"], "memory_hit");
        assert_eq!(report["phases"][0]["phase"], "similarity_scoring");
        assert_eq!(report["environment"]["execution"]["mode"], "in_process");
    }

    #[test]
    fn served_timing_is_reported_as_a_shared_server_search() {
        let mut server = TimingRecorder::new(true, model_metadata());
        server.record_duration(Phase::TextInference, Some(Duration::from_millis(25)));
        server.set_corpus_size(7);
        server.set_query_cache_state(CacheState::Miss);
        server.set_model_sessions(ModelSessionStates {
            text: SessionState::Loaded,
            vision: SessionState::Busy,
        });
        let served = server.into_served().unwrap();
        let server_wall = served.wall;

        let mut client = TimingRecorder::new(true, model_metadata());
        client.record_duration(Phase::PathValidationCanonicalization, Some(Duration::ZERO));
        client.merge_served(served, server_wall + Duration::from_millis(2));
        client.finish();
        let mut output = Vec::new();
        client.write_to(&mut output).unwrap();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(report["environment"]["corpus_size"], 7);
        assert_eq!(report["environment"]["query_cache_state"], "miss");
        assert_eq!(
            report["environment"]["execution"],
            serde_json::json!({
                "mode": "shared_server",
                "model_sessions": {"text": "loaded", "vision": "busy"},
            })
        );
        let phases = report["phases"].as_array().unwrap();
        let phase = |name: &str| {
            phases
                .iter()
                .find(|phase| phase["phase"] == name)
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        assert_eq!(phase("text_inference")["elapsed_ms"], 25.0);
        assert_eq!(phase("path_validation_canonicalization")["invocations"], 1);
        assert_eq!(phase("socket_transport")["elapsed_ms"], 2.0);
    }

    #[test]
    fn disabled_recorders_neither_serve_nor_merge_timing() {
        assert!(
            TimingRecorder::disabled(model_metadata())
                .into_served()
                .is_none()
        );

        let served = TimingRecorder::new(true, model_metadata())
            .into_served()
            .unwrap();
        let mut client = TimingRecorder::disabled(model_metadata());
        client.merge_served(served, Duration::ZERO);
        assert_eq!(client.phase_invocations(Phase::SocketTransport), 0);
    }
}
