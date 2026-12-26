use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{CommandFactory, Parser, Subcommand, error::ErrorKind};

use super::terminal::OutputFormat;
use crate::application::{CacheMode, Query, References, SearchRequest};
use crate::model::ArtifactVerification;
use crate::ranking::{SimilarityThreshold, Thresholds};
use crate::timing::TimingDestination;

#[derive(Debug, Parser)]
#[command(
    version,
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true,
    about = "Rust-native visual grep for local folders, scripts, and AI agents"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) subcommand: Option<Subcommands>,

    #[arg(
        long,
        global = true,
        help = "Run in-process without using the shared server"
    )]
    pub(crate) no_server: bool,

    // With --image alone the first positional is a native path. Clap's
    // allow_missing_positional would skip text followed by an option.
    #[arg(
        required = true,
        value_name = "QUERY_OR_PATH",
        help = "Text to find, or the search directory for image-only queries"
    )]
    query_or_path: Option<OsString>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Find similar images, excluding the references. Repeat up to 8 times, optionally with text"
    )]
    image: Option<Vec<PathBuf>>,

    #[arg(
        required_unless_present = "image",
        help = "Directory to search recursively"
    )]
    path: Option<PathBuf>,

    #[arg(
        short = 'n',
        long = "top",
        default_value = "5",
        help = "Number of results to return"
    )]
    top: NonZeroUsize,

    #[arg(
        short = 't',
        long = "threshold",
        allow_negative_numbers = true,
        help = "Minimum raw CLIP cosine similarity from -1.0 to 1.0 (default: 0.25 for text, 0.60 for --image). Sets both thresholds for combined searches. Use -1 to accept all scores"
    )]
    threshold: Option<SimilarityThreshold>,

    #[arg(
        long,
        value_name = "PATH",
        help = "Write a numbered PNG grid of matches (maximum --top 36)"
    )]
    contact_sheet: Option<PathBuf>,

    #[arg(
        long = "json",
        conflicts_with = "paths_only",
        help = "Output results as JSON"
    )]
    json: bool,

    #[arg(long = "paths-only", help = "Output only matching paths, one per line")]
    paths_only: bool,

    #[arg(
        short = '0',
        long = "null",
        conflicts_with = "json",
        help = "Output exact paths separated by NUL bytes"
    )]
    null: bool,

    #[arg(
        long = "reindex",
        conflicts_with = "no_cache",
        help = "Force re-embedding of all images"
    )]
    reindex: bool,

    #[arg(long = "no-cache", help = "Skip reading and writing the index cache")]
    no_cache: bool,

    #[arg(
        long = "index-path",
        value_name = "PATH",
        conflicts_with = "no_cache",
        help = "Store the index at PATH instead of inside the searched directory"
    )]
    index_path: Option<PathBuf>,

    #[arg(short = 'q', long = "quiet", help = "Suppress progress output")]
    quiet: bool,

    #[arg(
        long = "verify-models",
        help = "Fully re-hash each model artifact required by this search"
    )]
    verify_models: bool,

    #[arg(
        long = "timing",
        help = "Write one machine-readable phase timing report to stderr"
    )]
    timing: bool,

    #[arg(
        long = "timing-file",
        value_name = "PATH",
        requires = "timing",
        help = "Write the --timing report to PATH instead of stderr"
    )]
    timing_file: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Subcommands {
    /// Index a directory and prepare both models without searching
    Index {
        #[arg(long, value_name = "PATH", help = "Store the index at PATH")]
        index_path: Option<PathBuf>,
        #[arg(short = 'q', long = "quiet", help = "Suppress progress output")]
        quiet: bool,
        /// Directory to index recursively
        path: PathBuf,
    },
    /// Manage the shared socket server
    Server {
        #[command(subcommand)]
        action: ServerAction,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum ServerAction {
    /// Run the shared server in the foreground
    Run,
    /// Ask the shared server to finish active requests and shut down
    Stop,
}

pub(crate) struct Command {
    pub(crate) request: SearchRequest,
    pub(crate) contact_sheet: Option<PathBuf>,
    pub(crate) output_format: OutputFormat,
    pub(crate) quiet: bool,
    pub(crate) timing_destination: Option<TimingDestination>,
}

impl Cli {
    pub(crate) fn parse_cli() -> Self {
        Self::parse_args(std::env::args_os().collect()).unwrap_or_else(|error| error.exit())
    }

    fn parse_args(mut args: Vec<OsString>) -> Result<Self, clap::Error> {
        // Clap otherwise treats every leading option as the start of a search.
        if args.get(1).is_some_and(|arg| arg == "--no-server")
            && args
                .get(2)
                .and_then(|arg| arg.to_str())
                .is_some_and(|name| Self::command().find_subcommand(name).is_some())
        {
            args.swap(1, 2);
        }
        let cli = Self::try_parse_from(args)?;
        if cli.no_server
            && matches!(
                cli.subcommand,
                Some(Subcommands::Server {
                    action: ServerAction::Run | ServerAction::Stop
                })
            )
        {
            return Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                "--no-server cannot be used with server commands",
            ));
        }
        Ok(cli)
    }

    pub(crate) fn into_command(self) -> Result<Command, clap::Error> {
        if self.contact_sheet.is_some() && self.top.get() > crate::contact_sheet::MAX_RESULTS {
            return Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                format!(
                    "--contact-sheet requires --top of {} or less",
                    crate::contact_sheet::MAX_RESULTS
                ),
            ));
        }
        let first = self.query_or_path.ok_or_else(missing_path)?;
        let references = self
            .image
            .map(References::new)
            .transpose()
            .map_err(|error| Self::command().error(ErrorKind::ValueValidation, error))?;
        let (query, path) = match (self.path, references) {
            (Some(path), None) => (Query::Text(parse_query(first)?), path),
            (Some(path), Some(image)) => (
                Query::TextAndImage {
                    text: parse_query(first)?,
                    image,
                },
                path,
            ),
            (None, Some(image)) => {
                let path = PathBuf::from(first);
                if !path.exists() {
                    return Err(missing_path());
                }
                (Query::Image(image), path)
            }
            (None, None) => return Err(missing_path()),
        };
        let cache_mode = if self.no_cache {
            CacheMode::Disabled
        } else if self.reindex {
            CacheMode::Reindex
        } else {
            CacheMode::Use
        };
        let output_format = if self.null {
            OutputFormat::PathsNull
        } else if self.json {
            OutputFormat::Json
        } else if self.paths_only {
            OutputFormat::PathsOnly
        } else {
            OutputFormat::Text
        };

        let thresholds = match self.threshold {
            Some(value) => Thresholds {
                text: value,
                image: value,
            },
            None => Thresholds::default(),
        };
        Ok(Command {
            request: SearchRequest::new(
                query,
                path,
                self.top,
                thresholds,
                cache_mode,
                self.index_path,
                if self.verify_models {
                    ArtifactVerification::Full
                } else {
                    ArtifactVerification::Fast
                },
            ),
            contact_sheet: self.contact_sheet,
            output_format,
            quiet: self.quiet,
            timing_destination: self
                .timing
                .then(|| TimingDestination::new(self.timing_file)),
        })
    }
}

fn missing_path() -> clap::Error {
    Cli::command().error(
        ErrorKind::MissingRequiredArgument,
        "provide a search directory; with --image, put a text query before the directory",
    )
}

fn parse_query(value: OsString) -> Result<String, clap::Error> {
    let text = value.into_string().map_err(|_| {
        Cli::command().error(ErrorKind::InvalidUtf8, "text query must be valid UTF-8")
    })?;
    if text.trim().is_empty() {
        return Err(Cli::command().error(
            ErrorKind::ValueValidation,
            "query must contain non-whitespace characters",
        ));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_sheet_preserves_output_format() {
        for (flag, format) in [
            ("--json", OutputFormat::Json),
            ("--paths-only", OutputFormat::PathsOnly),
            ("-0", OutputFormat::PathsNull),
        ] {
            let command = Cli::try_parse_from([
                "visiongrep",
                "bike",
                "photos",
                "--top",
                "16",
                flag,
                "--contact-sheet",
                "sheet.png",
            ])
            .unwrap()
            .into_command()
            .unwrap();
            assert_eq!(command.contact_sheet, Some(PathBuf::from("sheet.png")));
            assert_eq!(command.output_format, format);
        }
    }

    #[test]
    fn only_contact_sheets_limit_top_to_36() {
        let args = ["visiongrep", "bike", "photos", "--top", "37"];
        assert!(Cli::try_parse_from(args).unwrap().into_command().is_ok());
        let cli =
            Cli::try_parse_from(args.into_iter().chain(["--contact-sheet", "sheet.png"])).unwrap();
        assert_eq!(
            cli.into_command().err().unwrap().kind(),
            ErrorKind::ArgumentConflict
        );
        let command = Cli::try_parse_from([
            "visiongrep",
            "bike",
            "photos",
            "--top",
            "36",
            "--contact-sheet",
            "sheet.png",
        ])
        .unwrap()
        .into_command()
        .unwrap();
        assert_eq!(command.output_format, OutputFormat::Text);
    }

    #[test]
    fn server_run_takes_no_arguments() {
        let cli =
            Cli::parse_args(["visiongrep", "server", "run"].map(OsString::from).to_vec()).unwrap();
        assert!(matches!(
            cli.subcommand,
            Some(Subcommands::Server {
                action: ServerAction::Run
            })
        ));
        assert!(Cli::try_parse_from(["visiongrep", "server", "run", "photos"]).is_err());
        let args = ["visiongrep", "--no-server", "server", "run"];
        let error = Cli::parse_args(args.map(OsString::from).to_vec()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn index_requires_a_directory_and_accepts_index_options() {
        let cli = Cli::try_parse_from([
            "visiongrep",
            "index",
            "--index-path",
            "photos.db",
            "--quiet",
            "photos",
        ])
        .unwrap();
        let Some(Subcommands::Index {
            path,
            index_path,
            quiet,
        }) = cli.subcommand
        else {
            panic!("expected the index subcommand");
        };
        assert_eq!(path, PathBuf::from("photos"));
        assert_eq!(index_path, Some(PathBuf::from("photos.db")));
        assert!(quiet);
        for args in [
            vec!["visiongrep", "index"],
            vec!["visiongrep", "index", "photos", "--top", "3"],
            vec!["visiongrep", "index", "photos", "--no-cache"],
        ] {
            assert!(Cli::try_parse_from(&args).is_err(), "accepted {args:?}");
        }
    }

    #[test]
    fn subcommand_name_can_still_be_a_literal_query() {
        let cli = Cli::try_parse_from(["visiongrep", "--top", "5", "server", "photos"]).unwrap();
        assert_eq!(cli.query_or_path, Some("server".into()));
        assert!(cli.subcommand.is_none());
        let cli = Cli::try_parse_from(["visiongrep", "--top", "5", "index", "photos"]).unwrap();
        assert_eq!(cli.query_or_path, Some("index".into()));
        assert!(cli.subcommand.is_none());
    }

    #[test]
    fn global_no_server_can_precede_or_follow_a_subcommand() {
        for args in [
            ["visiongrep", "--no-server", "index", "photos"],
            ["visiongrep", "index", "photos", "--no-server"],
        ] {
            let cli = Cli::parse_args(args.map(OsString::from).to_vec()).unwrap();
            assert!(cli.no_server);
            assert!(cli.subcommand.is_some());
        }
        for args in [
            ["visiongrep", "--no-server", "server", "stop"],
            ["visiongrep", "server", "stop", "--no-server"],
        ] {
            let error = Cli::parse_args(args.map(OsString::from).to_vec()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
        }
    }

    #[test]
    fn missing_image_search_directory_suggests_combined_syntax() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("drum");
        let args = [
            "visiongrep".as_ref(),
            missing.as_os_str(),
            "--image".as_ref(),
            "ref.jpg".as_ref(),
        ];
        let cli = Cli::try_parse_from(args).unwrap();
        let Err(error) = cli.into_command() else {
            panic!("expected a missing directory error")
        };
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
        assert!(error.to_string().contains(
            "provide a search directory; with --image, put a text query before the directory"
        ));
    }

    #[test]
    fn image_query_accepts_options_before_or_after_an_existing_directory() {
        for args in [
            vec!["visiongrep", "--image", "reference.png", "."],
            vec!["visiongrep", ".", "--image", "reference.png"],
            vec!["visiongrep", "--image", "reference.png", "--", "."],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            let command = cli.into_command().unwrap();
            assert_eq!(command.request.path(), std::path::Path::new("."));
            assert_eq!(
                command.request.query(),
                &Query::Image(PathBuf::from("reference.png").into())
            );
        }
    }

    #[test]
    fn repeated_images_surround_positionals_and_count_before_deduplication() {
        for positionals in [vec!["."], vec!["night", "."]] {
            let args = ["visiongrep", "--image", "a"]
                .into_iter()
                .chain(positionals)
                .chain(["--image", "b", "--image", "a"]);
            let command = Cli::try_parse_from(args).unwrap().into_command().unwrap();
            let image = match command.request.query() {
                Query::Image(image) | Query::TextAndImage { image, .. } => image,
                Query::Text(_) => panic!("missing images"),
            };
            assert_eq!(image.paths(), [PathBuf::from("a"), PathBuf::from("b")]);
        }
        let args = ["visiongrep", "."]
            .into_iter()
            .chain(["--image", "a"].into_iter().cycle().take(18));
        let error = Cli::try_parse_from(args)
            .unwrap()
            .into_command()
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), 2);
        assert!(error.to_string().contains("--image"));
    }

    #[test]
    fn text_query_keeps_its_original_positional_arguments() {
        let cli = Cli::try_parse_from(["visiongrep", "red bicycle", "photos"]).unwrap();
        assert_eq!(cli.query_or_path, Some("red bicycle".into()));
        assert_eq!(cli.path, Some(PathBuf::from("photos")));
        assert!(cli.image.is_none());
    }

    #[test]
    fn a_query_and_search_path_are_required() {
        for args in [
            vec!["visiongrep"],
            vec!["visiongrep", "photos"],
            vec!["visiongrep", "--image", "reference.png"],
            vec!["visiongrep", "--image"],
        ] {
            assert!(Cli::try_parse_from(&args).is_err(), "accepted {args:?}");
        }
    }

    #[test]
    fn image_query_accepts_native_non_utf8_paths() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let image = OsString::from_vec(b"query-\xff.png".to_vec());
        let cli = Cli::try_parse_from([
            OsString::from("visiongrep"),
            OsString::from("--image"),
            image.clone(),
            OsString::from("photos"),
        ])
        .unwrap();
        assert_eq!(cli.image, Some(vec![PathBuf::from(image)]));
    }

    #[test]
    fn combined_query_accepts_image_before_or_after_text() {
        for args in [
            ["visiongrep", "robot", "--image", "ref.png", "photos"],
            ["visiongrep", "--image", "ref.png", "robot", "photos"],
            ["visiongrep", "robot", "photos", "--image", "ref.png"],
        ] {
            let command = Cli::try_parse_from(args).unwrap().into_command().unwrap();
            assert_eq!(
                command.request.query(),
                &Query::TextAndImage {
                    text: "robot".into(),
                    image: PathBuf::from("ref.png").into()
                }
            );
        }
    }

    #[test]
    fn thresholds_resolve_once_for_all_query_forms() {
        for args in [
            &["visiongrep", "robot", "photos"][..],
            &["visiongrep", "--image", "robot.png", "."],
            &["visiongrep", "robot", "--image", "robot.png", "photos"],
        ] {
            let command = Cli::try_parse_from(args).unwrap().into_command().unwrap();
            let defaults = command.request.thresholds();
            assert_eq!(defaults.text.get(), 0.25);
            assert_eq!(defaults.image.get(), 0.60);
            for value in ["0.4", "-1"] {
                let cli = Cli::try_parse_from(args.iter().copied().chain(["--threshold", value]))
                    .unwrap();
                let thresholds = cli.into_command().unwrap().request.thresholds();
                assert_eq!(thresholds.text.get(), value.parse::<f32>().unwrap());
                assert_eq!(thresholds.image, thresholds.text);
            }
        }
    }

    #[test]
    fn model_verification_is_opt_in() {
        let default = Cli::try_parse_from(["visiongrep", "robot", "photos"]).unwrap();
        assert!(!default.verify_models);
        let explicit =
            Cli::try_parse_from(["visiongrep", "robot", "photos", "--verify-models"]).unwrap();
        assert!(explicit.verify_models);
        assert!(explicit.into_command().is_ok());
    }

    #[test]
    fn reindex_conflicts_with_no_cache() {
        assert!(
            Cli::try_parse_from(["visiongrep", "robot", "photos", "--reindex", "--no-cache",])
                .is_err()
        );
    }

    #[test]
    fn blank_query_is_rejected() {
        assert!(
            Cli::try_parse_from(["visiongrep", "   ", "photos"])
                .unwrap()
                .into_command()
                .is_err()
        );
    }

    #[test]
    fn null_output_is_accepted_with_paths_only() {
        let cli =
            Cli::try_parse_from(["visiongrep", "robot", "photos", "--paths-only", "-0"]).unwrap();

        assert!(matches!(
            cli.into_command().unwrap().output_format,
            OutputFormat::PathsNull
        ));
    }

    #[test]
    fn timing_file_requires_timing() {
        assert!(
            Cli::try_parse_from([
                "visiongrep",
                "robot",
                "photos",
                "--timing-file",
                "timing.json",
            ])
            .is_err()
        );
    }

    #[test]
    fn custom_index_conflicts_with_no_cache() {
        assert!(
            Cli::try_parse_from([
                "visiongrep",
                "robot",
                "photos",
                "--index-path",
                "index.db",
                "--no-cache",
            ])
            .is_err()
        );
    }
}
