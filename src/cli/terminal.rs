use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use indicatif::{ProgressBar, ProgressStyle};

use crate::application::{Query, SearchEvent};
use crate::error::VisionGrepError;
use crate::index::IngestEvent;
use crate::model::ArtifactEvent;
use crate::ranking::{SearchResult, Thresholds};
use crate::shared_server::Event;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Text,
    Json,
    PathsOnly,
    PathsNull,
}

pub(crate) struct Terminal {
    output_format: OutputFormat,
    quiet: bool,
    progress: Option<ProgressBar>,
}

impl Terminal {
    pub(crate) fn new(output_format: OutputFormat, quiet: bool) -> Self {
        Self {
            output_format,
            quiet,
            progress: None,
        }
    }

    pub(crate) fn handle_event(&mut self, event: SearchEvent) {
        match event {
            SearchEvent::WaitingForIndex => self.waiting_for_index(),
            SearchEvent::Index(event) => self.handle_ingest_event(event),
            SearchEvent::Artifact(event) => self.handle_artifact_event(event),
        }
    }

    pub(crate) fn handle_server_event(&mut self, event: Event) {
        match event {
            Event::WaitingForIndex => self.waiting_for_index(),
            Event::IndexStarted { total } => {
                self.handle_ingest_event(IngestEvent::Started { total })
            }
            Event::ImageProcessed => self.handle_ingest_event(IngestEvent::ImageProcessed),
            Event::ImageSkipped(message) => {
                if !self.quiet {
                    eprintln!("warning: {message}");
                }
            }
            Event::IndexFinished => self.handle_ingest_event(IngestEvent::Finished),
            Event::DownloadStarted { artifact } => {
                if !self.quiet {
                    eprintln!("Downloading {artifact}...");
                }
            }
            Event::ContentLength { bytes } => {
                self.handle_artifact_event(ArtifactEvent::ContentLength { bytes })
            }
            Event::BytesRead { bytes } => {
                self.handle_artifact_event(ArtifactEvent::BytesRead { bytes })
            }
            #[cfg(target_os = "macos")]
            Event::CompilingVision => self.handle_artifact_event(ArtifactEvent::CompilingVision),
            Event::DownloadFinished => self.handle_artifact_event(ArtifactEvent::DownloadFinished),
        }
    }

    fn waiting_for_index(&self) {
        if !self.quiet {
            eprintln!("waiting for another visiongrep request to finish with this index");
        }
    }

    /// Reports the closest candidate of a search that found no match.
    pub(crate) fn write_closest(
        &self,
        query: &Query,
        thresholds: Thresholds,
        result: &SearchResult,
    ) {
        // The diagnostic is best effort: failing to write it, for example to a closed stderr,
        // must not turn a completed no-match search into an operational error.
        let _ = self.write_closest_to(&mut io::stderr().lock(), query, thresholds, result);
    }

    fn write_closest_to(
        &self,
        output: &mut impl Write,
        query: &Query,
        thresholds: Thresholds,
        result: &SearchResult,
    ) -> io::Result<()> {
        match query {
            Query::Text(_) => write!(output, "no image reached the threshold {}", thresholds.text)?,
            Query::Image(_) => write!(
                output,
                "no image reached the threshold {}",
                thresholds.image
            )?,
            Query::TextAndImage { .. } => write!(
                output,
                "no image reached both thresholds (image {}, text {})",
                thresholds.image, thresholds.text
            )?,
        }
        write!(output, "; closest: {:.3} ", result.score)?;
        write_escaped_path(output, &result.path)?;
        if let Some(terms) = result.terms {
            write!(output, " (image {:.3}", terms.image_score)?;
            if let Some(text) = terms.text_score {
                write!(output, ", text {text:.3}")?;
            }
            write!(output, ")")?;
        }
        writeln!(output)
    }

    /// Serializes results to stdout without lossy path conversion.
    ///
    /// Text and paths-only formats write native Unix path bytes. JSON remains fallible because JSON
    /// strings require Unicode.
    pub(crate) fn write_results(&self, results: &[SearchResult]) -> Result<(), VisionGrepError> {
        let stdout = io::stdout();
        let mut output = io::BufWriter::new(stdout.lock());
        self.write_results_to(&mut output, results)
    }

    fn write_results_to(
        &self,
        output: &mut impl Write,
        results: &[SearchResult],
    ) -> Result<(), VisionGrepError> {
        match self.output_format {
            OutputFormat::Json => {
                if let Some(result) = results.iter().find(|result| result.path.to_str().is_none()) {
                    return Err(VisionGrepError::NonUtf8JsonPath {
                        path: result.path.clone(),
                    });
                }
                serde_json::to_writer_pretty(&mut *output, results)
                    .map_err(|source| VisionGrepError::JsonOutput { source })?;
                writeln!(output)?;
            }
            OutputFormat::PathsOnly => {
                for result in results {
                    write_path(output, &result.path)?;
                    writeln!(output)?;
                }
            }
            OutputFormat::PathsNull => {
                for result in results {
                    write_path(output, &result.path)?;
                    output.write_all(&[0])?;
                }
            }
            OutputFormat::Text => {
                if !self.quiet && !results.is_empty() {
                    writeln!(output, "score\tpath")?;
                }
                for result in results {
                    write!(output, "{:.3}\t", result.score)?;
                    write_escaped_path(output, &result.path)?;
                    writeln!(output)?;
                }
            }
        }

        output.flush()?;
        Ok(())
    }

    fn handle_ingest_event(&mut self, event: IngestEvent) {
        if self.quiet {
            return;
        }

        match event {
            IngestEvent::Started { total } => {
                eprintln!("Indexing {total} images...");
                self.progress = Some(ProgressBar::new(total));
            }
            IngestEvent::ImageProcessed => {
                if let Some(progress) = &self.progress {
                    progress.inc(1);
                    // The bar is hidden when stderr is not a terminal, as for agents and logs.
                    if progress.is_hidden()
                        && let Some(line) =
                            plain_progress_line(progress.position(), progress.length())
                    {
                        eprintln!("{line}");
                    }
                }
            }
            IngestEvent::ImageSkipped(error) => eprintln!("warning: {error}"),
            IngestEvent::Finished => self.finish_progress(),
            IngestEvent::Artifact(event) => self.handle_artifact_event(event),
        }
    }

    fn handle_artifact_event(&mut self, event: ArtifactEvent) {
        if self.quiet {
            return;
        }

        match event {
            ArtifactEvent::DownloadStarted { artifact } => {
                eprintln!("Downloading {artifact}...");
            }
            ArtifactEvent::ContentLength { bytes } => {
                let progress = ProgressBar::new(bytes);
                if let Ok(style) = ProgressStyle::with_template(
                    "[{bar:40.cyan/blue}] {bytes}/{total_bytes} {bytes_per_sec} eta {eta}",
                ) {
                    progress.set_style(style);
                }
                self.progress = Some(progress);
            }
            ArtifactEvent::BytesRead { bytes } => {
                if let Some(progress) = &self.progress {
                    progress.inc(bytes);
                }
            }
            #[cfg(target_os = "macos")]
            ArtifactEvent::CompilingVision => {
                eprintln!("Compiling vision model for this Mac (one time)")
            }
            ArtifactEvent::DownloadFinished => self.finish_progress(),
        }
    }

    fn finish_progress(&mut self) {
        if let Some(progress) = self.progress.take() {
            progress.finish_and_clear();
        }
    }
}

const PLAIN_PROGRESS_INTERVAL: u64 = 256;

/// Periodic indexing progress for readers that cannot display a progress bar.
fn plain_progress_line(processed: u64, total: Option<u64>) -> Option<String> {
    let total = total?;
    (processed.is_multiple_of(PLAIN_PROGRESS_INTERVAL) && processed < total)
        .then(|| format!("Indexed {processed}/{total} images"))
}

fn write_path(output: &mut impl Write, path: &Path) -> io::Result<()> {
    output.write_all(path.as_os_str().as_bytes())
}

/// Writes a path as one tab-separated field on one line.
///
/// Valid UTF-8 runs are written as text with backslash, record separators, and control characters
/// escaped. Only bytes that are not valid UTF-8 use `\xNN`, so each character has one spelling
/// regardless of what else the path contains.
fn write_escaped_path(output: &mut impl Write, path: &Path) -> io::Result<()> {
    for chunk in path.as_os_str().as_bytes().utf8_chunks() {
        for character in chunk.valid().chars() {
            match character {
                '\\' => output.write_all(b"\\\\")?,
                '\t' => output.write_all(b"\\t")?,
                '\n' => output.write_all(b"\\n")?,
                '\r' => output.write_all(b"\\r")?,
                character if character.is_control() => {
                    write!(output, "{}", character.escape_unicode())?;
                }
                character => write!(output, "{character}")?,
            }
        }
        for byte in chunk.invalid() {
            write!(output, "\\x{byte:02x}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    use std::path::PathBuf;

    use super::*;

    fn result(path: PathBuf) -> SearchResult {
        SearchResult {
            score: 0.5,
            path,
            terms: None,
        }
    }

    #[test]
    fn plain_progress_reports_every_interval_until_the_last_image() {
        assert_eq!(plain_progress_line(1, Some(1000)), None);
        assert_eq!(
            plain_progress_line(256, Some(1000)).as_deref(),
            Some("Indexed 256/1000 images")
        );
        assert_eq!(plain_progress_line(257, Some(1000)), None);
        assert_eq!(
            plain_progress_line(768, Some(1000)).as_deref(),
            Some("Indexed 768/1000 images")
        );
        // Completion is reported by the command's own summary line.
        assert_eq!(plain_progress_line(512, Some(512)), None);
        assert_eq!(plain_progress_line(256, None), None);
    }

    #[test]
    fn quiet_closest_diagnostic_escapes_native_paths() {
        let terminal = Terminal::new(OutputFormat::Json, true);
        let path = PathBuf::from(OsString::from_vec(b"a\xff\n.png".to_vec()));
        let mut output = Vec::new();
        terminal
            .write_closest_to(
                &mut output,
                &Query::Image(PathBuf::from("ref.png").into()),
                Thresholds::default(),
                &result(path),
            )
            .unwrap();
        assert_eq!(
            output,
            b"no image reached the threshold 0.6; closest: 0.500 a\\xff\\n.png\n"
        );
    }

    #[test]
    fn combined_closest_escapes_native_paths_and_reports_raw_scores() {
        let terminal = Terminal::new(OutputFormat::Json, true);
        let mut output = Vec::new();
        let query = Query::TextAndImage {
            text: "night".into(),
            image: PathBuf::from("ref.png").into(),
        };
        let closest = SearchResult {
            path: OsString::from_vec(b"a\xff\n.png".to_vec()).into(),
            score: 0.812,
            terms: Some(crate::ranking::TermScores {
                image_score: 0.612,
                text_score: Some(0.214),
            }),
        };
        terminal
            .write_closest_to(&mut output, &query, Thresholds::default(), &closest)
            .unwrap();
        assert_eq!(output,b"no image reached both thresholds (image 0.6, text 0.25); closest: 0.812 a\\xff\\n.png (image 0.612, text 0.214)\n");
    }

    #[test]
    fn closest_diagnostic_prints_the_threshold_without_rounding() {
        let terminal = Terminal::new(OutputFormat::Text, false);
        let threshold = crate::ranking::SimilarityThreshold::try_from(0.2549).unwrap();
        let mut output = Vec::new();
        terminal
            .write_closest_to(
                &mut output,
                &Query::Text("night".into()),
                Thresholds {
                    text: threshold,
                    ..Thresholds::default()
                },
                &result(PathBuf::from("a.png")),
            )
            .unwrap();
        assert!(output.starts_with(b"no image reached the threshold 0.2549;"));
    }

    #[test]
    fn text_output_escapes_record_separators() {
        let terminal = Terminal::new(OutputFormat::Text, true);
        let mut output = Vec::new();

        terminal
            .write_results_to(&mut output, &[result(PathBuf::from("a\tb\nc.jpg"))])
            .unwrap();

        assert_eq!(output, b"0.500\ta\\tb\\nc.jpg\n");
    }

    #[test]
    fn text_output_escapes_backslashes_and_control_characters() {
        let terminal = Terminal::new(OutputFormat::Text, true);
        let mut output = Vec::new();
        terminal
            .write_results_to(
                &mut output,
                &[result(PathBuf::from("café\\a\rb\u{1b}.png"))],
            )
            .unwrap();
        assert_eq!(output, "0.500\tcafé\\\\a\\rb\\u{1b}.png\n".as_bytes());
    }

    #[test]
    fn text_output_escapes_non_utf8_paths_without_losing_bytes() {
        let terminal = Terminal::new(OutputFormat::Text, true);
        let path = PathBuf::from(OsString::from_vec(b"a\\b\xff\n.png".to_vec()));
        let mut output = Vec::new();
        terminal
            .write_results_to(&mut output, &[result(path)])
            .unwrap();
        assert_eq!(output, b"0.500\ta\\\\b\\xff\\n.png\n");
    }

    #[test]
    fn text_output_keeps_valid_utf8_readable_around_invalid_bytes() {
        let terminal = Terminal::new(OutputFormat::Text, true);
        let mut bytes = "café".as_bytes().to_vec();
        bytes.extend_from_slice(b"\xff\x1b.jpg");
        let path = PathBuf::from(OsString::from_vec(bytes));
        let mut output = Vec::new();

        terminal
            .write_results_to(&mut output, &[result(path)])
            .unwrap();

        assert_eq!(output, "0.500\tcafé\\xff\\u{1b}.jpg\n".as_bytes());
    }

    #[test]
    fn null_output_preserves_exact_non_utf8_paths() {
        let terminal = Terminal::new(OutputFormat::PathsNull, true);
        let path = PathBuf::from(OsString::from_vec(vec![b'a', 0xff, b'.', b'j']));
        let mut output = Vec::new();

        terminal
            .write_results_to(&mut output, &[result(path)])
            .unwrap();

        assert_eq!(output, [b'a', 0xff, b'.', b'j', 0]);
    }

    #[test]
    fn json_rejects_non_utf8_paths_explicitly() {
        let terminal = Terminal::new(OutputFormat::Json, true);
        let path = PathBuf::from(OsString::from_vec(vec![0xff]));
        let mut output = Vec::new();

        let error = terminal
            .write_results_to(&mut output, &[result(path)])
            .unwrap_err();

        assert!(matches!(error, VisionGrepError::NonUtf8JsonPath { .. }));
    }

    #[test]
    fn broken_pipe_is_reported_as_normal_termination() {
        struct BrokenPipeWriter;

        impl Write for BrokenPipeWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }
        }

        let terminal = Terminal::new(OutputFormat::PathsOnly, true);
        let error = terminal
            .write_results_to(&mut BrokenPipeWriter, &[result(PathBuf::from("image.jpg"))])
            .unwrap_err();

        assert!(error.is_broken_pipe());
    }
}
