use std::path::Path;

use super::terminal::{OutputFormat, Terminal};
use crate::application::prepare_index;
use crate::error::VisionGrepError;
use crate::model::{ArtifactVerification, Models};
use crate::shared_server;
use crate::timing::{TimingDestination, TimingRecorder};

/// Runs `visiongrep index`, reporting progress and the final image count on stderr.
pub(crate) fn index(
    path: &Path,
    index_path: Option<&Path>,
    quiet: bool,
    no_server: bool,
    destination: Option<TimingDestination>,
) -> Result<(), VisionGrepError> {
    let mut terminal = Terminal::new(OutputFormat::Text, quiet);
    let remote = if no_server || destination.is_some() {
        None
    } else {
        shared_server::index(path, index_path, |event| {
            terminal.handle_server_event(event)
        })?
    };
    let images = match remote {
        Some(images) => images,
        None => {
            let models = Models::new(ArtifactVerification::Fast);
            let mut timing =
                TimingRecorder::new(destination.is_some(), crate::model::timing_metadata());
            let count = prepare_index(
                path,
                index_path,
                &models,
                None,
                &mut |event| terminal.handle_event(event),
                &mut timing,
            )?;
            timing.finish();
            if let Some(destination) = destination {
                timing.write(&destination)?;
            }
            count
        }
    };
    if !quiet {
        eprintln!(
            "Indexed {} images in {}; searches are ready",
            images,
            path.display()
        );
    }
    Ok(())
}
