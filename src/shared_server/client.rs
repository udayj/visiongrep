use std::ffi::OsString;
use std::io::{self, BufRead, BufReader};
use std::os::unix::ffi::OsStringExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use super::address::socket_path;
use super::protocol::{Event, Request, Response, ResultItem, Target, write_line};
use crate::application::{Candidates, SearchRequest, resolve_root};
use crate::error::VisionGrepError;
use crate::index::{IndexLocation, SearchRoot};
use crate::ranking::{Ranking, SearchResult};
use crate::timing::{Phase, TimingRecorder};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(2);

/// Runs a search on the shared server, or returns `None` when the caller should run it in-process.
///
/// When `timing` is enabled, the server measures its phases and they are merged into `timing`.
pub(crate) fn search(
    request: &SearchRequest,
    on_event: impl FnMut(Event),
    timing: &mut TimingRecorder,
) -> Result<Option<Ranking>, VisionGrepError> {
    // Validate locally first so errors name the user's paths and an invalid request starts no server.
    let validation_started = timing.start();
    // can_use_server() already excludes lists. None tells the caller to run in-process.
    let Candidates::Directory(path) = request.candidates() else {
        return Ok(None);
    };
    let (root, target) = resolve_target(path, request.index_path())?;
    let query = request.query().resolve()?.into();
    timing.record(Phase::PathValidationCanonicalization, validation_started);
    let connection_started = timing.start();
    let stream = connect_or_start();
    timing.record(Phase::ServerConnection, connection_started);
    let Some(stream) = stream else {
        return Ok(None);
    };
    let request = Request::Search {
        target,
        query,
        top: request.top(),
        thresholds: request.thresholds(),
        reindex: request.is_reindex(),
        timing: timing.is_enabled(),
    };
    let request_started = timing.start();
    let reply = send_request(stream, &request, on_event)?;
    let round_trip = request_started.map(|started| started.elapsed());
    let (results, closest) = match reply {
        Reply::Response(Response::Results {
            results,
            closest,
            timing: served,
        }) => {
            match (served, round_trip) {
                (Some(served), Some(round_trip)) => timing.merge_served(served, round_trip),
                (None, None) => {}
                _ => return Err(invalid_response()),
            }
            (results, closest)
        }
        Reply::Unanswered => return Ok(None),
        _ => return Err(invalid_response()),
    };
    let to_result = |item: ResultItem| SearchResult {
        path: root.display_path().join(OsString::from_vec(item.path)),
        score: item.score,
        terms: item.terms,
    };
    let ranking = if results.is_empty() {
        Ranking::NoMatch {
            closest: closest.map(to_result),
        }
    } else if closest.is_some() {
        return Err(invalid_response());
    } else {
        Ranking::Matches(results.into_iter().map(to_result).collect())
    };
    Ok(Some(ranking))
}

pub(crate) fn index(
    path: &Path,
    index: Option<&Path>,
    on_event: impl FnMut(Event),
) -> Result<Option<usize>, VisionGrepError> {
    let (_, target) = resolve_target(path, index)?;
    let Some(stream) = connect_or_start() else {
        return Ok(None);
    };
    match send_request(stream, &Request::Index(target), on_event)? {
        Reply::Response(Response::Indexed(count)) => Ok(Some(count)),
        Reply::Unanswered => Ok(None),
        _ => Err(invalid_response()),
    }
}

pub(crate) fn stop() -> Result<(), VisionGrepError> {
    let path = socket_path(&std::env::current_exe()?)?;
    let stream = match UnixStream::connect(path) {
        Ok(stream) => stream,
        Err(error) if no_listener(&error) => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    match send_request(stream, &Request::Stop, |_| {})? {
        Reply::Response(Response::Stopped) | Reply::Unanswered => Ok(()),
        _ => Err(invalid_response()),
    }
}

fn resolve_target(
    path: &Path,
    index: Option<&Path>,
) -> Result<(SearchRoot, Target), VisionGrepError> {
    let root = resolve_root(path)?;
    let index = IndexLocation::resolve(root.filesystem_path(), index)?;
    let target = Target::new(&root, &index);
    Ok((root, target))
}

enum Reply {
    Response(Response),
    /// The server closed the connection before sending anything; the caller falls back
    /// to an in-process run.
    Unanswered,
}

/// Sends one request, forwards progress events, and returns the server's final reply.
fn send_request(
    mut stream: UnixStream,
    request: &Request,
    mut on_event: impl FnMut(Event),
) -> Result<Reply, VisionGrepError> {
    // A queued connection can close during the write. Read any response already sent.
    match write_line(&mut stream, request) {
        Ok(()) => {}
        Err(VisionGrepError::Io(error)) if peer_closed(&error) => {}
        Err(error) => return Err(error),
    }
    let mut input = BufReader::new(stream);
    let mut line = Vec::new();
    let mut received_event = false;
    loop {
        line.clear();
        let count = match input.read_until(b'\n', &mut line) {
            Ok(count) => count,
            Err(error) if peer_closed(&error) => 0,
            Err(error) => return Err(error.into()),
        };
        if count == 0 {
            if !received_event && line.is_empty() {
                return Ok(Reply::Unanswered);
            }
            return Err(VisionGrepError::SocketRemote {
                message: "server closed the connection".to_owned(),
            });
        }
        match serde_json::from_slice(&line).map_err(|_| invalid_response())? {
            Response::Event(event) => {
                received_event = true;
                on_event(event);
            }
            Response::Error(message) => return Err(VisionGrepError::SocketRemote { message }),
            response => return Ok(Reply::Response(response)),
        }
    }
}

fn peer_closed(error: &io::Error) -> bool {
    // macOS reports a write to a Unix socket whose peer has already been torn down as
    // `ENOTCONN` rather than `EPIPE`.
    matches!(
        error.kind(),
        io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::NotConnected
    )
}

fn invalid_response() -> VisionGrepError {
    VisionGrepError::SocketRemote {
        message: "invalid server response".to_owned(),
    }
}

fn no_listener(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
    )
}

fn connect_or_start() -> Option<UnixStream> {
    let executable = std::env::current_exe().ok()?;
    let path = socket_path(&executable).ok()?;
    match UnixStream::connect(&path) {
        Ok(stream) => return Some(stream),
        Err(error) if no_listener(&error) => {}
        Err(_) => return None,
    }
    let mut child = Command::new(executable)
        .args(["server", "run"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .ok()?;
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    loop {
        match UnixStream::connect(&path) {
            Ok(stream) => return Some(stream),
            Err(error) if no_listener(&error) => {}
            Err(_) => return None,
        }
        if Instant::now() >= deadline
            || child
                .try_wait()
                .ok()?
                .is_some_and(|status| !status.success())
        {
            return None;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;

    use super::*;
    use crate::application::{CacheMode, Query};
    use crate::model::ArtifactVerification;

    #[test]
    fn connection_close_allows_fallback_only_before_a_response() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("request.sock");
        let listener = UnixListener::bind(&path).unwrap();
        for event in [None, Some(Event::IndexFinished)] {
            let expect_event = event.is_some();
            let mut received = false;
            let response = thread::scope(|scope| {
                scope.spawn(|| {
                    let (mut stream, _) = listener.accept().unwrap();
                    if let Some(event) = event {
                        let mut request = String::new();
                        BufReader::new(&stream).read_line(&mut request).unwrap();
                        write_line(&mut stream, &Response::Event(event)).unwrap();
                    }
                });
                send_request(UnixStream::connect(&path).unwrap(), &Request::Stop, |_| {
                    received = true;
                })
            });
            assert_eq!(received, expect_event);
            if expect_event {
                assert!(
                    matches!(response, Err(VisionGrepError::SocketRemote { message })
                    if message == "server closed the connection")
                );
            } else {
                assert!(matches!(response, Ok(Reply::Unanswered)));
            }
        }
    }

    #[test]
    fn image_query_is_validated_before_contacting_the_server() {
        let directory = tempfile::tempdir().unwrap();
        let query = directory.path().join("not-a-file");
        std::fs::create_dir(&query).unwrap();
        let request = SearchRequest::new(
            Query::Image(query.clone().into()),
            Candidates::Directory(directory.path().to_owned()),
            std::num::NonZeroUsize::MIN,
            crate::ranking::Thresholds::default(),
            CacheMode::Use,
            None,
            ArtifactVerification::Fast,
        );
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let result = search(
            &request,
            |_| panic!("no server should be contacted"),
            &mut timing,
        );
        assert!(matches!(
            result,
            Err(VisionGrepError::QueryImageNotFile { path }) if path == query
        ));
    }
}
