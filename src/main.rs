#![deny(unsafe_code)]

mod application;
mod cli;
mod contact_sheet;
mod decode;
mod embedding;
mod error;
mod index;
mod model;
mod pillow_resize;
mod ranking;
mod shared_server;
mod timing;

use crate::application::search_with_models;
use crate::cli::{Cli, ServerAction, Subcommands, Terminal};
use crate::error::VisionGrepError;
use crate::model::Models;
use crate::ranking::Ranking;
use crate::timing::{Phase, TimingRecorder};

fn main() {
    let exit_status = match run() {
        Ok(status) => status,
        Err(error) => {
            eprintln!("visiongrep: {error}");
            ExitStatus::OperationalError
        }
    };

    std::process::exit(exit_status.code());
}

fn run() -> Result<ExitStatus, VisionGrepError> {
    let mut cli = Cli::parse_cli();
    let no_server = cli.no_server;
    match cli.subcommand.take() {
        Some(Subcommands::Index {
            path,
            index_path,
            quiet,
            timing,
        }) => {
            crate::cli::index(
                &path,
                index_path.as_deref(),
                quiet,
                no_server,
                timing.into_destination(),
            )?;
            return Ok(ExitStatus::Found);
        }
        Some(Subcommands::Server {
            action: ServerAction::Run,
        }) => {
            shared_server::run()?;
            return Ok(ExitStatus::Found);
        }
        Some(Subcommands::Server {
            action: ServerAction::Stop,
        }) => {
            shared_server::stop()?;
            return Ok(ExitStatus::Found);
        }
        None => {}
    }
    let command = cli.into_command().unwrap_or_else(|error| error.exit());
    let mut timing = TimingRecorder::new(
        command.timing_destination.is_some(),
        crate::model::timing_metadata(),
    );
    let mut terminal = Terminal::new(command.output_format, command.quiet);
    let socket_ranking = if !no_server && command.request.can_use_server() {
        shared_server::search(
            &command.request,
            |event| terminal.handle_server_event(event),
            &mut timing,
        )?
    } else {
        None
    };
    let (ranking, models) = match socket_ranking {
        Some(ranking) => (ranking, None),
        None => {
            let models = Models::new(command.request.artifact_verification());
            let outcome = search_with_models(
                &command.request,
                &models,
                None,
                &mut |event| terminal.handle_event(event),
                &mut timing,
            )?;
            let skipped = outcome.skipped_unsupported;
            if skipped > 0 && !command.quiet {
                let files = if skipped == 1 { "file" } else { "files" };
                eprintln!(
                    "visiongrep: skipped {skipped} listed {files} with unsupported extensions"
                );
            }
            if let Some(write) = outcome.pending_query_write {
                let write_started = timing.start();
                write.persist()?;
                timing.record(Phase::QueryCacheWrite, write_started);
            }
            (outcome.ranking, Some(models))
        }
    };
    let status = match &ranking {
        Ranking::Matches(results) => {
            if let Some(path) = &command.contact_sheet {
                contact_sheet::write(results, path)?;
            }
            ExitStatus::Found
        }
        Ranking::NoMatch { closest } => {
            if let Some(result) = closest {
                terminal.write_closest(
                    command.request.query(),
                    command.request.thresholds(),
                    result,
                );
            }
            ExitStatus::NoMatches
        }
    };

    let output_started = timing.start();
    let output = terminal.write_results(ranking.matches());
    timing.record(Phase::OutputSerialization, output_started);
    drop(models);
    timing.finish();
    if let Some(destination) = &command.timing_destination {
        timing.write(destination)?;
    }

    preserve_status_on_broken_pipe(status, output)
}

/// A downstream reader closing early is successful pipeline behavior, but it must not change
/// whether the completed search found a match.
fn preserve_status_on_broken_pipe(
    status: ExitStatus,
    output: Result<(), VisionGrepError>,
) -> Result<ExitStatus, VisionGrepError> {
    match output {
        Ok(()) => Ok(status),
        Err(error) if error.is_broken_pipe() => Ok(status),
        Err(error) => Err(error),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExitStatus {
    Found,
    NoMatches,
    OperationalError,
}

impl ExitStatus {
    fn code(self) -> i32 {
        match self {
            Self::Found => 0,
            Self::NoMatches => 1,
            Self::OperationalError => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    fn broken_pipe() -> Result<(), VisionGrepError> {
        Err(VisionGrepError::Io(io::Error::from(
            io::ErrorKind::BrokenPipe,
        )))
    }

    #[test]
    fn broken_pipe_preserves_no_match_status() {
        assert_eq!(
            preserve_status_on_broken_pipe(ExitStatus::NoMatches, broken_pipe()).unwrap(),
            ExitStatus::NoMatches
        );
    }

    #[test]
    fn broken_pipe_preserves_found_status() {
        assert_eq!(
            preserve_status_on_broken_pipe(ExitStatus::Found, broken_pipe()).unwrap(),
            ExitStatus::Found
        );
    }

    #[test]
    fn other_output_errors_are_not_suppressed() {
        let error = VisionGrepError::Io(io::Error::other("injected output failure"));

        assert!(preserve_status_on_broken_pipe(ExitStatus::Found, Err(error)).is_err());
    }
}
