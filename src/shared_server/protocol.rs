use std::ffi::OsString;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::application::{References, ResolvedQuery, SearchEvent};
use crate::error::VisionGrepError;
use crate::index::{IndexLocation, IngestEvent, SearchRoot};
use crate::model::ArtifactEvent;
use crate::ranking::{TermScores, Thresholds};
use crate::timing::ServedTiming;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum Request {
    Search {
        target: Target,
        query: Query,
        top: NonZeroUsize,
        thresholds: Thresholds,
        reindex: bool,
        /// Asks the server to measure the search and return its phases with the results.
        timing: bool,
    },
    Index(Target),
    Stop,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Target {
    root: Vec<u8>,
    index: Vec<u8>,
}

impl Target {
    /// Takes resolved locations so only absolute paths reach the wire.
    pub(super) fn new(root: &SearchRoot, index: &IndexLocation) -> Self {
        Self {
            root: root.filesystem_path().as_os_str().as_bytes().to_vec(),
            index: index.path().as_os_str().as_bytes().to_vec(),
        }
    }

    pub(super) fn into_paths(self) -> io::Result<(PathBuf, PathBuf)> {
        Ok((absolute_path(self.root)?, absolute_path(self.index)?))
    }
}

pub(super) fn absolute_path(bytes: Vec<u8>) -> io::Result<PathBuf> {
    let path = PathBuf::from(OsString::from_vec(bytes));
    if path.is_absolute() && !path.as_os_str().as_bytes().contains(&0) {
        return Ok(path);
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected an absolute path",
    ))
}

#[derive(Serialize, Deserialize)]
pub(super) enum Query {
    Text(String),
    Image(References),
    TextAndImage { text: String, image: References },
}

impl Serialize for References {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.paths().iter().map(|path| path.as_os_str().as_bytes()))
    }
}

impl<'de> Deserialize<'de> for References {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let paths = Vec::<Vec<u8>>::deserialize(deserializer)?
            .into_iter()
            .map(absolute_path)
            .collect::<io::Result<_>>()
            .map_err(serde::de::Error::custom)?;
        Self::new(paths).map_err(serde::de::Error::custom)
    }
}

impl From<ResolvedQuery<'_>> for Query {
    fn from(query: ResolvedQuery<'_>) -> Self {
        match query {
            ResolvedQuery::TextAndImage { text, image } => Self::TextAndImage {
                text: text.to_owned(),
                image,
            },
            ResolvedQuery::Text(text) => Self::Text(text.to_owned()),
            ResolvedQuery::Image(path) => Self::Image(path),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Response {
    Event(Event),
    Results {
        results: Vec<ResultItem>,
        closest: Option<ResultItem>,
        /// Present only when the request asked for timing.
        timing: Option<ServedTiming>,
    },
    Indexed(usize),
    Stopped,
    Error(String),
}

#[derive(Serialize, Deserialize)]
pub(super) struct ResultItem {
    pub(super) path: Vec<u8>,
    pub(super) score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) terms: Option<TermScores>,
}

#[derive(Serialize, Deserialize)]
pub(crate) enum Event {
    WaitingForIndex,
    IndexStarted {
        total: u64,
    },
    ImageProcessed,
    ImageSkipped(String),
    IndexFinished,
    DownloadStarted {
        artifact: String,
    },
    ContentLength {
        bytes: u64,
    },
    BytesRead {
        bytes: u64,
    },
    #[cfg(target_os = "macos")]
    CompilingVision,
    DownloadFinished,
}

impl From<SearchEvent> for Event {
    fn from(event: SearchEvent) -> Self {
        match event {
            SearchEvent::WaitingForIndex => Self::WaitingForIndex,
            SearchEvent::Index(IngestEvent::Started { total }) => Self::IndexStarted { total },
            SearchEvent::Index(IngestEvent::ImageProcessed) => Self::ImageProcessed,
            SearchEvent::Index(IngestEvent::ImageSkipped(error)) => {
                Self::ImageSkipped(error.to_string())
            }
            SearchEvent::Index(IngestEvent::Finished) => Self::IndexFinished,
            SearchEvent::Index(IngestEvent::Artifact(event)) | SearchEvent::Artifact(event) => {
                event.into()
            }
        }
    }
}

impl From<ArtifactEvent> for Event {
    fn from(event: ArtifactEvent) -> Self {
        match event {
            ArtifactEvent::DownloadStarted { artifact } => Self::DownloadStarted {
                artifact: artifact.to_owned(),
            },
            ArtifactEvent::ContentLength { bytes } => Self::ContentLength { bytes },
            ArtifactEvent::BytesRead { bytes } => Self::BytesRead { bytes },
            #[cfg(target_os = "macos")]
            ArtifactEvent::CompilingVision => Self::CompilingVision,
            ArtifactEvent::DownloadFinished => Self::DownloadFinished,
        }
    }
}

pub(super) fn write_line(
    output: &mut impl Write,
    value: &impl Serialize,
) -> Result<(), VisionGrepError> {
    let mut bytes =
        serde_json::to_vec(value).map_err(|source| VisionGrepError::JsonOutput { source })?;
    bytes.push(b'\n');
    output.write_all(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::*;
    use crate::timing::{CacheState, ModelSessionStates, Phase, SessionState, TimingRecorder};

    #[test]
    fn search_parameters_use_json_numbers_and_reject_out_of_range_values() {
        let valid = json!({
            "Search": {
                "target": {"root": [47], "index": [47, 255]},
                "query": {"TextAndImage": {"text":"night", "image":[[47, 255],[47, 97]]}},
                "top": 5,
                "thresholds": {"text": -1.0, "image":0.5},
                "reindex": false,
                "timing": true,
            }
        });
        let request: Request = serde_json::from_value(valid.clone()).unwrap();
        assert_eq!(serde_json::to_value(request).unwrap(), valid);

        for (field, value) in [
            ("top", json!(0)),
            ("query", json!({"Image": []})),
            ("query", json!({"Image": vec![vec![47]; 9]})),
            ("thresholds", json!({"text":0.25,"image":1.01})),
            ("thresholds", json!({"text":-1.01,"image":0.5})),
            ("timing", json!("yes")),
        ] {
            let mut invalid = valid.clone();
            invalid["Search"][field] = value;
            assert!(serde_json::from_value::<Request>(invalid).is_err());
        }
    }

    #[test]
    fn served_timing_round_trips_in_a_results_response() {
        let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
        timing.record_duration(Phase::TextInference, Some(Duration::from_millis(25)));
        timing.set_query_cache_state(CacheState::Miss);
        timing.set_model_sessions(ModelSessionStates {
            text: SessionState::Loaded,
            vision: SessionState::Unloaded,
        });
        let response = Response::Results {
            results: vec![ResultItem {
                path: b"a.png".to_vec(),
                score: 0.5,
                terms: Some(TermScores {
                    image_score: 0.75,
                    text_score: Some(0.25),
                }),
            }],
            closest: None,
            timing: timing.into_served(),
        };
        let sent = serde_json::to_value(&response).unwrap();
        assert_eq!(
            sent["Results"]["results"][0]["terms"],
            json!({"image_score":0.75,"text_score":0.25})
        );
        let timing = &sent["Results"]["timing"];
        assert_eq!(
            timing["phases"]["text_inference"],
            json!({"elapsed": {"secs": 0, "nanos": 25_000_000}, "invocations": 1})
        );
        assert_eq!(timing["query_cache_state"], "miss");
        assert_eq!(timing["model_sessions"]["text"], "loaded");

        let received: Response = serde_json::from_value(sent.clone()).unwrap();
        assert_eq!(serde_json::to_value(received).unwrap(), sent);
    }

    #[test]
    fn untimed_results_round_trip_closest_with_native_path_bytes() {
        let timing = TimingRecorder::new(false, crate::model::timing_metadata());
        let response = Response::Results {
            results: Vec::new(),
            closest: Some(ResultItem {
                path: b"a\xff.png".to_vec(),
                score: 0.5,
                terms: None,
            }),
            timing: timing.into_served(),
        };
        let sent = serde_json::to_value(response).unwrap();
        assert_eq!(
            sent,
            json!({"Results": {"results": [], "closest": {
            "path": b"a\xff.png", "score": 0.5
        }, "timing": null}})
        );
        let received: Response = serde_json::from_value(sent.clone()).unwrap();
        assert_eq!(serde_json::to_value(received).unwrap(), sent);
    }

    #[test]
    fn validates_native_path_bytes() {
        let path = b"/tmp/\xff.png".to_vec();
        let target = Target {
            root: path.clone(),
            index: path.clone(),
        };
        let bytes = serde_json::to_vec(&target).unwrap();
        let target: Target = serde_json::from_slice(&bytes).unwrap();
        let (root, index) = target.into_paths().unwrap();
        assert_eq!(root.as_os_str().as_bytes(), path);
        assert_eq!(index, root);
        assert!(absolute_path(b"relative".to_vec()).is_err());
        assert!(absolute_path(b"/tmp/\0.png".to_vec()).is_err());
    }

    #[test]
    fn resolved_image_query_keeps_native_path_bytes() {
        let path = b"/tmp/\xff.png".to_vec();
        let query = ResolvedQuery::Image(PathBuf::from(OsString::from_vec(path.clone())).into());
        assert_eq!(
            serde_json::to_value(Query::from(query)).unwrap(),
            json!({"Image":[path]})
        );
    }
}
