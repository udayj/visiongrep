# Changelog

## Unreleased

- Combine text and a reference image with `visiongrep "at night" --image ref.jpg ./photos`.
  Results must pass both thresholds and are ranked by the sum of robust z-scores. Combined
  JSON results include both raw cosines as `image_score` and `text_score`.
- Raise the default `--image` threshold to 0.60 and keep text at 0.25. When no image meets
  the threshold, report the closest candidate's score and path on stderr, even with `--quiet`.
  Text output no longer prints its column header when nothing matches.
- Reuse in-memory image index snapshots across searches in the shared server.
- Run the text model only on a query's tokens instead of padding every query to 77. On an Apple
  M4 Pro, a novel text query on a warm shared server drops from 11.5 to 5.9 ms (`text_inference`
  8.0 → 3.8 ms). The text model stays FP32 and its embeddings match the previous model, but its
  file changes, so cached query embeddings are re-embedded once; image indexes are unchanged.
- `--timing` searches use the shared server instead of forcing an in-process run, so warm-server
  latency can be broken down by phase. The report adds `environment.execution`, which records
  whether the shared server served the search and whether each model session was already loaded.
  Use `--no-server --timing` to time an in-process run.
- Time phases that were previously untimed or merged into others: server connection, socket
  transport, index lock wait, model session lock wait, query cache lookup and write, index close,
  and `--reindex` index installation.
- Stop counting the macOS total-memory lookup (a `sysctl` subprocess) toward `total_wall_ms`.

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
