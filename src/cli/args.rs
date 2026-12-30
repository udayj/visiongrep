use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{ArgGroup, Args, CommandFactory, Parser, Subcommand, error::ErrorKind};

use super::terminal::OutputFormat;
use crate::application::{CacheMode, Candidates, Query, References, SearchRequest};
use crate::model::ArtifactVerification;
use crate::ranking::{SimilarityThreshold, Thresholds};
use crate::timing::TimingDestination;

#[derive(Debug, Parser)]
#[command(
    version,
    // Not required here: into_command reports a missing source after a stray positional, which
    // usually means a directory given the old way.
    group = ArgGroup::new("source").args(["dir", "files0_from"]).multiple(true),
    group = ArgGroup::new("search").args(["query", "image"]).required(true).multiple(true),
    override_usage = "visiongrep [OPTIONS] <QUERY> --dir <DIR>
       visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR>
       visiongrep [OPTIONS] <QUERY> --files0-from <FILE>
       visiongrep [OPTIONS] --image <FILE> [QUERY] --files0-from <FILE>
       visiongrep [OPTIONS] <QUERY> --dir <DIR> --files0-from <FILE>
       visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR> --files0-from <FILE>
       visiongrep index --dir <DIR> [OPTIONS]",
    after_help = r#"Examples:
  visiongrep "red car" --dir ./photos
  visiongrep --image ref.jpg --dir ./photos
  visiongrep "at night" --image ref.jpg -d ./photos
  fd -0 -t f --changed-within 30d . ./photos | visiongrep "sunset" -d ./photos --files0-from -
  fd -0 -t f . ./photos | visiongrep "sunset" --files0-from -
  visiongrep "people" -d ./photos -0 | visiongrep "at night" --files0-from - --json
  visiongrep index --dir ./photos"#,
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

    #[arg(help = "Text to find")]
    query: Option<String>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Find similar images, excluding the references. Repeat up to 8 times, optionally with text"
    )]
    image: Option<Vec<PathBuf>>,

    #[arg(
        short = 'd',
        long,
        help = "Directory to search recursively or use as the index root for a file list"
    )]
    dir: Option<PathBuf>,

    #[arg(hide = true)]
    extra: Vec<OsString>,

    #[arg(
        long,
        value_name = "FILE",
        conflicts_with_all = ["reindex", "no_cache"],
        help = "Search NUL-separated paths from FILE (- for stdin) in-process. Add --dir to reuse and update its index"
    )]
    files0_from: Option<PathBuf>,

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
        requires = "dir",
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

    #[command(flatten)]
    timing: TimingArgs,
}

#[derive(Debug, Args)]
pub(crate) struct TimingArgs {
    #[arg(
        long = "timing",
        help = "Write a machine-readable phase timing report to stderr (index runs in-process)"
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

impl TimingArgs {
    pub(crate) fn into_destination(self) -> Option<TimingDestination> {
        self.timing
            .then(|| TimingDestination::new(self.timing_file))
    }
}

#[derive(Debug, Subcommand)]
pub(crate) enum Subcommands {
    /// Index a directory and prepare both models without searching
    Index {
        #[command(flatten)]
        timing: TimingArgs,
        #[arg(long, value_name = "PATH", help = "Store the index at PATH")]
        index_path: Option<PathBuf>,
        #[arg(short = 'q', long = "quiet", help = "Suppress progress output")]
        quiet: bool,
        /// Directory to index recursively
        #[arg(short = 'd', long = "dir", value_name = "DIR")]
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
        let cli = Self::try_parse_from(&args)?;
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
        if let Some(extra) = self.extra.first() {
            let extra = extra.to_string_lossy();
            let message = if self.dir.is_none() && self.files0_from.is_none() {
                format!(
                    "unexpected argument '{extra}'; pass the search directory with --dir {extra}"
                )
            } else {
                format!("unexpected argument '{extra}'")
            };
            return Err(Self::command().error(ErrorKind::UnknownArgument, message));
        }
        if self.contact_sheet.is_some() && self.top.get() > crate::contact_sheet::MAX_RESULTS {
            return Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                format!(
                    "--contact-sheet requires --top of {} or less",
                    crate::contact_sheet::MAX_RESULTS
                ),
            ));
        }
        let references = self
            .image
            .map(References::new)
            .transpose()
            .map_err(|error| Self::command().error(ErrorKind::ValueValidation, error))?;
        if self
            .query
            .as_ref()
            .is_some_and(|text| text.trim().is_empty())
        {
            return Err(Self::command().error(
                ErrorKind::ValueValidation,
                "query must contain non-whitespace characters",
            ));
        }
        let query = match (self.query, references) {
            (Some(text), None) => Query::Text(text),
            (Some(text), Some(image)) => Query::TextAndImage { text, image },
            (None, Some(image)) => Query::Image(image),
            (None, None) => {
                return Err(Self::command().error(
                    ErrorKind::MissingRequiredArgument,
                    "provide a text query or --image FILE",
                ));
            }
        };
        let candidates = match (self.dir, self.files0_from) {
            (Some(dir), None) => Candidates::Directory(dir),
            (dir, Some(list)) => Candidates::FileList { list, dir },
            (None, None) => {
                return Err(Self::command().error(
                    ErrorKind::MissingRequiredArgument,
                    "provide --dir DIR or --files0-from FILE",
                ));
            }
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
                candidates,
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
            timing_destination: self.timing.into_destination(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_searches_accept_text_images_and_chained_output_in_process() {
        for args in [
            vec!["outdoor portraits", "--files0-from", "-", "--json"],
            vec!["sunset", "--files0-from", "list.bin"],
            vec!["--image", "ref.jpg", "--files0-from", "-"],
            vec!["at night", "--image", "ref.jpg", "--files0-from", "-"],
            vec!["people", "--files0-from", "-", "--top", "100", "-0"],
            vec![
                "outdoor portraits",
                "--files0-from",
                "-",
                "--top",
                "10",
                "--json",
            ],
        ] {
            let cli = Cli::try_parse_from(["visiongrep"].into_iter().chain(args)).unwrap();
            let command = cli.into_command().unwrap();
            assert!(!command.request.can_use_server());
        }
    }

    #[test]
    fn list_cache_options_require_a_directory_and_incremental_updates() {
        let error = command_error(&["q", "--files0-from", "-", "--index-path", "index.db"]);
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
        assert!(error.to_string().contains("--dir"));
        for flag in ["--reindex", "--no-cache"] {
            for dir in [vec![], vec!["-d", "."]] {
                let mut args = vec!["q", "--files0-from", "-", flag];
                args.extend(dir);
                assert_eq!(command_error(&args).kind(), ErrorKind::ArgumentConflict);
            }
        }
    }

    #[test]
    fn indexed_lists_run_in_process() {
        for query in [vec!["q"], vec!["--image", "ref.jpg"]] {
            let args = ["visiongrep"].into_iter().chain(query).chain([
                "--dir",
                "photos",
                "--files0-from",
                "-",
                "--index-path",
                "index.db",
            ]);
            let request = Cli::try_parse_from(args)
                .unwrap()
                .into_command()
                .unwrap()
                .request;
            assert_eq!(
                request.candidates(),
                &Candidates::FileList {
                    list: "-".into(),
                    dir: Some("photos".into()),
                }
            );
            assert_eq!(request.index_path(), Some(std::path::Path::new("index.db")));
            assert!(!request.can_use_server());
        }
    }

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
                "--dir",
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
        let args = ["visiongrep", "bike", "--dir", "photos", "--top", "37"];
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
            "--dir",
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
            "--dir",
            "photos",
        ])
        .unwrap();
        let Some(Subcommands::Index {
            path,
            index_path,
            quiet,
            timing,
        }) = cli.subcommand
        else {
            panic!("expected the index subcommand");
        };
        assert_eq!(path, PathBuf::from("photos"));
        assert_eq!(index_path, Some(PathBuf::from("photos.db")));
        assert!(quiet);
        assert!(timing.into_destination().is_none());
        for args in [
            vec!["visiongrep", "index"],
            vec!["visiongrep", "index", "photos"],
            vec!["visiongrep", "index", "--dir", "photos", "--top", "3"],
            vec!["visiongrep", "index", "--dir", "photos", "--no-cache"],
        ] {
            assert!(Cli::try_parse_from(&args).is_err(), "accepted {args:?}");
        }
    }

    #[test]
    fn index_accepts_timing_to_stderr_or_file() {
        for file in [None, Some("report.json")] {
            let mut args = vec!["visiongrep", "index", "--dir", "photos", "--timing"];
            if let Some(path) = file {
                args.extend(["--timing-file", path]);
            }
            let Some(Subcommands::Index { timing, .. }) =
                Cli::try_parse_from(args).unwrap().subcommand
            else {
                panic!("expected index");
            };
            match timing.into_destination().unwrap() {
                TimingDestination::Stderr => assert!(file.is_none()),
                TimingDestination::File(path) => assert_eq!(Some(path), file.map(PathBuf::from)),
            }
        }
    }

    #[test]
    fn index_timing_file_requires_timing() {
        let error = Cli::try_parse_from([
            "visiongrep",
            "index",
            "--dir",
            "photos",
            "--timing-file",
            "report.json",
        ])
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn subcommand_name_can_still_be_a_literal_query() {
        let cli =
            Cli::try_parse_from(["visiongrep", "--top", "5", "server", "--dir", "photos"]).unwrap();
        assert_eq!(cli.query, Some("server".into()));
        assert!(cli.subcommand.is_none());
        let cli =
            Cli::try_parse_from(["visiongrep", "--top", "5", "index", "--dir", "photos"]).unwrap();
        assert_eq!(cli.query, Some("index".into()));
        assert!(cli.subcommand.is_none());
    }

    #[test]
    fn global_no_server_can_precede_or_follow_a_subcommand() {
        for args in [
            ["visiongrep", "--no-server", "index", "--dir", "photos"],
            ["visiongrep", "index", "-d", "photos", "--no-server"],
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
    fn repeated_images_surround_positionals_and_count_before_deduplication() {
        for positionals in [vec!["-d", "."], vec!["night", "-d", "."]] {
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
        let args = ["visiongrep", "-d", "."]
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
    fn usage_shows_all_search_forms() {
        let usage = Cli::command().render_usage().to_string();
        for form in [
            "visiongrep [OPTIONS] <QUERY> --dir <DIR>",
            "visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR>",
            "visiongrep [OPTIONS] <QUERY> --files0-from <FILE>",
            "visiongrep [OPTIONS] --image <FILE> [QUERY] --files0-from <FILE>",
            "visiongrep [OPTIONS] <QUERY> --dir <DIR> --files0-from <FILE>",
            "visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR> --files0-from <FILE>",
            "visiongrep index --dir <DIR> [OPTIONS]",
        ] {
            assert!(usage.contains(form), "{usage}");
        }
    }

    #[test]
    fn search_forms_select_the_query_and_candidates() {
        let image = || PathBuf::from("ref.jpg").into();
        let combined = || Query::TextAndImage {
            text: "at night".into(),
            image: image(),
        };
        let dir = || Candidates::Directory(".".into());
        let list = || Candidates::FileList {
            list: "-".into(),
            dir: None,
        };
        for (args, query, candidates) in [
            (
                vec!["--image", "ref.jpg", ".", "--files0-from", "-"],
                Query::TextAndImage {
                    text: ".".into(),
                    image: image(),
                },
                list(),
            ),
            (
                vec!["red car", "--dir", "."],
                Query::Text("red car".into()),
                dir(),
            ),
            (
                vec!["--image", "ref.jpg", "--dir", "."],
                Query::Image(image()),
                dir(),
            ),
            (
                vec!["--image", "ref.jpg", "at night", "-d", "."],
                combined(),
                dir(),
            ),
            (
                vec![".", "--files0-from", "list.bin"],
                Query::Text(".".into()),
                Candidates::FileList {
                    list: "list.bin".into(),
                    dir: None,
                },
            ),
            (
                vec!["--image", "ref.jpg", "--files0-from", "-"],
                Query::Image(image()),
                list(),
            ),
            (
                vec!["--image", "ref.jpg", "at night", "--files0-from", "-"],
                combined(),
                list(),
            ),
        ] {
            let cli = Cli::try_parse_from(["visiongrep"].into_iter().chain(args)).unwrap();
            let request = cli.into_command().unwrap().request;
            assert_eq!(request.query(), &query);
            assert_eq!(request.candidates(), &candidates);
        }
    }

    fn command_error(args: &[&str]) -> clap::Error {
        let args = ["visiongrep"]
            .iter()
            .chain(args)
            .map(OsString::from)
            .collect();
        match Cli::parse_args(args) {
            Ok(cli) => cli.into_command().err().unwrap(),
            Err(error) => error,
        }
    }

    #[test]
    fn search_requires_a_query_and_at_least_one_source() {
        for (args, phrase) in [
            (vec![], "required"),
            (vec!["--dir", "."], "required"),
            (vec!["--files0-from", "-"], "required"),
            (vec!["q"], "provide --dir DIR or --files0-from FILE"),
            (
                vec!["--image", "ref.jpg"],
                "provide --dir DIR or --files0-from FILE",
            ),
        ] {
            let error = command_error(&args);
            assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{args:?}");
            assert!(error.to_string().contains(phrase), "{error}");
        }
    }

    #[test]
    fn extra_positionals_suggest_dir_only_without_a_source() {
        for (args, message) in [
            (
                vec!["q", "./photos"],
                "unexpected argument './photos'; pass the search directory with --dir ./photos",
            ),
            (
                vec!["q", "a", "b", "c"],
                "unexpected argument 'a'; pass the search directory with --dir a",
            ),
            (vec!["q", "a", "--dir", "."], "unexpected argument 'a'\n"),
            (
                vec!["q", "a", "--files0-from", "-"],
                "unexpected argument 'a'\n",
            ),
        ] {
            let error = command_error(&args);
            assert_eq!(error.kind(), ErrorKind::UnknownArgument, "{args:?}");
            assert!(error.to_string().contains(message), "{error}");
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
            OsString::from("--dir"),
            OsString::from("photos"),
        ])
        .unwrap();
        assert_eq!(cli.image, Some(vec![PathBuf::from(image)]));
    }

    #[test]
    fn combined_query_accepts_image_before_or_after_text() {
        for args in [
            [
                "visiongrep",
                "robot",
                "--image",
                "ref.png",
                "--dir",
                "photos",
            ],
            [
                "visiongrep",
                "--image",
                "ref.png",
                "robot",
                "--dir",
                "photos",
            ],
            [
                "visiongrep",
                "robot",
                "--dir",
                "photos",
                "--image",
                "ref.png",
            ],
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
            &["visiongrep", "robot", "--dir", "photos"][..],
            &["visiongrep", "--image", "robot.png", "-d", "."],
            &[
                "visiongrep",
                "robot",
                "--image",
                "robot.png",
                "--dir",
                "photos",
            ],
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
        let default = Cli::try_parse_from(["visiongrep", "robot", "--dir", "photos"]).unwrap();
        assert!(!default.verify_models);
        let explicit =
            Cli::try_parse_from(["visiongrep", "robot", "--dir", "photos", "--verify-models"])
                .unwrap();
        assert!(explicit.verify_models);
        assert!(explicit.into_command().is_ok());
    }

    #[test]
    fn reindex_conflicts_with_no_cache() {
        assert!(
            Cli::try_parse_from([
                "visiongrep",
                "robot",
                "--dir",
                "photos",
                "--reindex",
                "--no-cache",
            ])
            .is_err()
        );
    }

    #[test]
    fn blank_query_is_rejected() {
        assert!(
            Cli::try_parse_from(["visiongrep", "   ", "--dir", "photos"])
                .unwrap()
                .into_command()
                .is_err()
        );
    }

    #[test]
    fn null_output_is_accepted_with_paths_only() {
        let cli = Cli::try_parse_from([
            "visiongrep",
            "robot",
            "--dir",
            "photos",
            "--paths-only",
            "-0",
        ])
        .unwrap();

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
                "--dir",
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
                "--dir",
                "photos",
                "--index-path",
                "index.db",
                "--no-cache",
            ])
            .is_err()
        );
    }
}
