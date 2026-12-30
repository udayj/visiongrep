# Changelog

## Unreleased

- On Apple Silicon, use native Core ML for image embeddings. The first use downloads
  the 176 MB FP16 vision model and compiles it for the Mac. Existing INT8 indexes
  re-embed their images once. Linux keeps INT8 vision and all platforms keep FP32 ONNX text.
- Add `--timing` and `--timing-file PATH` to `visiongrep index`. Timed indexing runs
  in-process and reports database writes as well as image processing and inference.

## 0.7.0

- **Breaking change.** Pass the directory with `--dir DIR` or `-d DIR`, for searches and for
  `visiongrep index`. The only positional search argument is the text query, so a stray second
  positional is an error, with a hint to use `--dir` when no directory was given.
- Search a list of files with `--files0-from FILE`, or `--files0-from -` for stdin. Paths are
  NUL-separated, as printed by `fd -0`, `find -print0`, `git ls-files -z` or `visiongrep -0`, and
  relative paths start in the current directory. Results keep the spelling you supplied. A
  missing file, a directory or an empty entry is an error; files with unsupported extensions are
  skipped and counted on stderr. Without `--dir`, the listed images are embedded in memory on
  every run and no index is written.
- Add `--dir DIR` to a list search to reuse and update DIR's index. Every listed path must resolve
  inside DIR, only listed images are ranked, and new or changed listed images are added to the
  index so repeat searches skip image inference. Rows for unlisted images are left alone; a full
  directory search still cleans up deleted files.
- List searches always run in-process. `--reindex` and `--no-cache` can't be combined with
  `--files0-from`, and `--index-path` requires `--dir`.

## 0.6.1

- Give `--image` up to eight times for "more like these", alone or with a text query. Results
  are ranked by their mean cosine to the references and pass the image threshold when any
  reference reaches it, so a single reference behaves as before. Every reference is excluded
  from the results, and JSON adds the best cosine as `image_score`. There is no "unlike" image:
  subtracting one did not help in the `bench.py multi-image` benchmark, which also chose these
  rules.
- Add `--contact-sheet PATH` to save up to 36 matches as a numbered PNG grid in result order,
  so a person or agent can check matches visually by number. Nothing is written when no image
  matches.

## 0.6.0

Upgrading re-embeds every indexed image and cached text query once, on each folder's next use.

- Combine a text query with a reference image, as in `visiongrep "at night" --image ref.jpg
  ./photos`. A result must pass both the text and the image threshold, and results are ranked by
  the sum of each term's robust z-score across the folder, so the image term does not drown out
  the text. `--threshold` sets both thresholds. Combined JSON results add the raw cosines
  `image_score` and `text_score`; their `score` is the z-score sum, not a cosine.
- Raise the default `--image` threshold from 0.25 to 0.60 and keep text at 0.25. When no image
  meets the threshold, report the closest candidate's score and path on stderr, even with
  `--quiet`. Text output no longer prints its column header when nothing matches.
- Run the text model only on a query's tokens instead of padding every query to 77. On an Apple
  M4 Pro, a novel text query on a warm shared server drops from 11.5 to 5.9 ms (`text_inference`
  8.0 → 3.8 ms). The text model stays FP32 and its embeddings match the previous model, but its
  file changes, so cached query embeddings are re-embedded once.
- Decode large JPEGs and embedded RAW previews at 1/2, 1/4 or 1/8 scale when the short edge stays
  at least 512 pixels, falling back to a full decode if that fails. This reduces decoding work
  during indexing; existing indexes re-embed their images once.
- The shared server keeps up to 1,024 text query embeddings in memory and reuses them across
  folders, and writes new query embeddings to SQLite after replying.
- The shared server reuses in-memory image index snapshots across searches, skipping the SQLite
  vector load when a folder is unchanged.
- `--timing` searches use the shared server instead of forcing an in-process run, so warm-server
  latency can be broken down by phase. The report adds `environment.execution`, which records
  whether the shared server served the search and whether each model session was already loaded,
  and a `memory_hit` query cache state. Use `--no-server --timing` to time an in-process run.
- Time phases that were previously untimed or merged into others: server connection, socket
  transport, index lock wait, model session lock wait, query cache lookup and write, index close,
  and `--reindex` index installation.
- Stop counting the macOS total-memory lookup (a `sysctl` subprocess) toward `total_wall_ms`.
- Fall back to an in-process search on macOS when the shared server closes a connection while
  the request is being sent (`ENOTCONN`), instead of failing.
- Add offline benchmarks for score calibration and combined queries (`bench.py calibration` and
  `bench.py fusion`), which set the new image threshold and the combined ranking.

## 0.5.0

- Index the first frame of GIFs, the first page of TIFFs, and embedded JPEG previews in supported
  camera RAW files. Add HEIC and HEIF support on macOS.
- Start a shared socket server automatically for searches, indexing, and reindexing. It loads
  models on demand, serves multiple folders concurrently, and exits after 10 minutes idle.
  Use `server stop` to shut it down or `--no-server` for an in-process run.
- Run the shared server in the foreground with `visiongrep server run`, which replaces
  `serve --socket`. Remove `serve --stdio`; use the shared server or `--json` searches instead.
- Lock each SQLite index across requests and processes, including during database replacement
  by `--reindex`.
- Requests on an index being indexed or reindexed wait for that job to finish and print a
  waiting message to stderr unless `--quiet` is set.
- Cut text-query cold start: load the tokenizer while ONNX Runtime builds the text session, and
  start building that session as soon as the shared server binds its socket. On an Apple M4 Pro,
  one-shot searches drop from 212 to 177 ms and cold server searches from 206 to 161 ms.
- Validate `--image` queries before contacting the shared server, so invalid queries fail with
  the same errors as an in-process run and start no server.
- Escape non-printable characters in text-output paths per UTF-8 chunk: valid parts of a partly
  invalid path stay readable and only invalid bytes use `\xNN`.
- Tell agents in the README snippet when to stop searching for a subject that is not there.

## 0.4.2

- Add `visiongrep index DIR`, which downloads missing models, updates the index and prepares both
  models without running a query, so the first search after it only embeds the query.
- Report indexing progress as `Indexed N/TOTAL images` lines every 256 images when stderr is not a
  terminal, instead of printing nothing until indexing finishes.
- Document use with AI agents in the README.
- Remove the `cargo binstall` metadata; VisionGrep is not published to crates.io.

## 0.4.1

- Publish prebuilt macOS and Linux binaries with each GitHub release, installable with a shell
  installer or `cargo binstall visiongrep`. Add crates.io package metadata for
  `cargo install visiongrep`.

## 0.4.0

- Use a dynamically quantized INT8 vision model with the final projection and first transformer
  block kept in FP32. On COCO val2017 text-to-image retrieval, recall changed by -0.0035,
  -0.0031, and -0.0044 at 1, 5, and 10 respectively. AWS c7a.xlarge end-to-end searches
  are 61.5% faster for external images (871.4 → 335.6 ms) and 59.5% faster after 1% of
  images change (990.0 → 400.6 ms). Text queries are unchanged. Existing indexes re-embed
  images once on first use.

## 0.3.0

- Add `visiongrep serve --socket DIRECTORY`, an opt-in server that keeps the index and
  model sessions loaded. Ordinary cached searches for the same directory and index use it
  automatically while it is running and fall back to one-shot searches otherwise.
  `--no-cache`, `--reindex`, `--verify-models` and `--timing` always run one-shot.
- `serve` now requires exactly one of `--stdio` or `--socket`.
- Refuse `--reindex` while a socket server is running for the same index.
- Save optimized ONNX graphs under `models/optimized/` on first use and reuse compatible
  graphs in later processes to reduce model startup time. The cache adds about 578 MiB of
  disk and falls back to the source models when a graph cannot be used or saved.
- Replace the benchmark harness with `benchmarks/bench.py`: `prepare`, paired
  `compare` and `quality` runs, plus `aws-run`, `aws-fetch` and `aws-list` for
  self-terminating EC2 comparisons.

## 0.2.0

- Add `visiongrep serve --stdio DIRECTORY` for sequential JSONL searches in one process.
  Keep SQLite and lazily initialized text/vision sessions open between requests while
  refreshing the image index before every search.
- Support text and image requests, optional request IDs, per-request limits and
  thresholds, flushed responses, and recoverable request errors.
- Extend the benchmark profiles with persistent text and image-update sequences,
  separating first-use latency from warm queries and recording process peak memory.
  Use the `v0.2.0` release commit as the new benchmark reference.

## 0.1.0

- Initial command-line text and image search with a persistent SQLite image index.
