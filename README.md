# visiongrep

Search local images with a description, one or more reference images, or both. VisionGrep is a
Rust CLI that runs CLIP inference locally and caches embeddings in SQLite for repeated searches.
It recursively searches JPEG, PNG, WebP, BMP, GIF, TIFF, and supported camera RAW files without
following symbolic links. On macOS it also searches HEIC and HEIF files (`.heic`, `.heif`, `.hif`).
VisionGrep indexes the first frame of a GIF and the first page of a TIFF. For RAW files
(`.cr2`, `.nef`, `.arw`, `.dng`, `.rw2`, `.pef`, `.raf`, `.cr3`), it uses the embedded JPEG
preview and skips files without a usable preview at least 256 pixels on its short edge.

It is built to be called by scripts and AI coding agents as well as people: results go to stdout
in stable text, JSON or NUL-separated formats, diagnostics go to stderr, and exit codes separate
"no match" from errors. See [Use with AI agents](#use-with-ai-agents).

## Install

Prebuilt binaries are available for Apple Silicon macOS and Linux (x86_64 and arm64, glibc 2.39
or newer, such as Ubuntu 24.04). Intel Macs are not supported because ONNX Runtime publishes no
prebuilt CPU binaries for them. Install the latest release into `~/.cargo/bin`:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/udayj/visiongrep/releases/latest/download/visiongrep-installer.sh | sh
```

```sh
visiongrep "a dog on a beach" ./photos
visiongrep --image ./reference.jpg ./photos
visiongrep "at night" --image ./reference.jpg ./photos
visiongrep "a dog on a beach" ./photos --contact-sheet ./sheet.png
```

To build from a checkout instead, run `cargo build --release` and use
`./target/release/visiongrep`. Building needs Rust 1.89 or newer and a C compiler; the optimized
build takes several minutes.

Required model artifacts are downloaded automatically on first use. They are stored in
`$XDG_CACHE_HOME/visiongrep/models/`, or `~/.cache/visiongrep/models/` when `XDG_CACHE_HOME` is unset
or empty. Once the required models are cached, searches can run offline. An image query excludes
all reference images from results.

The DataComp CLIP vision model uses dynamic INT8 quantization, with the final projection and first
transformer block kept in FP32. The FP32 text model runs only on a query's tokens rather than a
fixed 77. The vision model is about 119 MB; the text model and tokenizer add
about 257 MB. Changing the vision model causes existing indexes to
re-embed images once on their next use; changing the text model re-embeds cached queries.

On first use, VisionGrep also saves an optimized ONNX graph under `models/optimized/` for each
model it loads. Later processes reuse compatible graphs to reduce model startup work. The vision
and text graphs are cached separately; the tokenizer is unchanged. The first use still pays the
optimization and save cost. On Apple Silicon, the optimized vision and text graphs measured about
119 MB and 254 MB respectively, adding about 373 MB of disk usage; sizes can vary by platform.
Already-running services reuse their loaded sessions.

Optimized graphs are tied to the source model, ONNX Runtime build and local hardware configuration.
If an optimized graph cannot be used or saved, VisionGrep falls back to the original model.
Removing `models/optimized/` causes the graphs to be rebuilt on subsequent use.
`--no-cache` bypasses the SQLite index, while model artifacts and optimized graphs remain cached.

## Options

```sh
visiongrep "sunset" ./photos --top 10 --threshold 0.3
visiongrep "sunset" ./photos --json
visiongrep --image a.jpg --image b.jpg ./photos --json
visiongrep "at night" --image ref.jpg ./photos --json
visiongrep "sunset" ./photos --paths-only
visiongrep "sunset" ./photos --top 12 --contact-sheet ./sheet.png
visiongrep "sunset" ./photos --index-path ./photos.db
visiongrep "sunset" ./photos --no-cache
visiongrep --help
```

By default, VisionGrep returns up to five results with a minimum cosine similarity of `0.25`
for text or `0.60` for `--image`. Use `--threshold` to override either default. Results go to
stdout. If no candidate meets the threshold, stderr shows the closest score and path when
available, even with `--quiet`.

```text
no image reached the threshold 0.6; closest: 0.552 ./photos/IMG_1.jpg
```

Give up to eight `--image` files to rank by mean cosine similarity across distinct references.
A match passes the image threshold if any reference reaches it, and JSON reports that best
cosine as `image_score` when there are several references. The `score` shown, in text output
too, is the mean, so it can be below the threshold for an image that passed. Excluding matches
with an “unlike” image is unsupported because it didn’t improve results in the benchmark.

For “like this, but at night”, use `visiongrep "at night" --image ref.jpg ./photos`.
A result must meet **both** cosine thresholds. An explicit `--threshold` sets both to the
same value. Use `--threshold -1` to return the top candidates regardless of score.

Combined searches rank by the sum of two robust z-scores. The image term uses the mean
cosine across references. Each term uses `(value - median) / (1.4826 × MAD)`, where MAD is
the median absolute deviation. Both statistics include all candidates before filtering and
exclude all references.
A term with zero MAD contributes zero. Text output and JSON report this sum as `score`. It is
not a cosine and has no fixed range; in a small folder it can reach about 10.
Combined JSON results include the best image and raw text cosines `image_score` and `text_score`.

`--contact-sheet PATH` also saves the matches as a numbered PNG grid, with label N for the Nth
result, so you can check them at a glance. It allows `--top` up to 36 and writes nothing when no
image matches.

Use `--null` for exact paths separated by NUL bytes, or `--quiet` to suppress progress.

Place a search option before a query that is also a subcommand name, as in
`visiongrep --top 5 server ./photos`.

Exit codes are `0` for matches, `1` for no matches, and `2` for an operational or argument error.

## Prepare a folder ahead of time

```sh
visiongrep index ./photos
```

`index` downloads any missing models, embeds new or changed images, and prepares both models'
optimized graphs, without running a query. Afterwards the first search only needs to embed its
query. It accepts `--index-path PATH` and `--quiet`, exits `0` on success and `2` on error, and
writes nothing to stdout. Run it again at any time; unchanged images are skipped.

Indexing saves its progress every 256 images, so an interrupted `index` or search resumes where
it stopped when run again. An interrupted model download restarts that file. When stderr is not a
terminal, progress is reported as `Indexed N/TOTAL images` lines instead of a progress bar.

## Use with AI agents

Coding agents with a shell, such as Claude Code or Codex, can call `visiongrep` directly. The
first use of a folder is the slow part: it downloads about 375 MB of models and embeds every image,
which can take minutes for a few thousand photos and exceed an agent's command timeout. Run
`visiongrep index DIR` once yourself before handing the folder to an agent, or let the agent run
it with a long timeout. After that, a new query takes well under a second and a repeated query
takes a few milliseconds. If an agent's command is cut off while indexing, running it again
continues from the saved progress.

Ordinary searches and indexing reuse a server that starts automatically. The same server can
search other folders while an indexing job is running.

Output for agents:

- `--json` prints an array of `{"path": ..., "score": ...}` objects in ranking order. Searches
  with several `--image` files or with text and `--image` add `image_score`, and the latter also
  `text_score`.
- `--contact-sheet PATH` writes a PNG regardless of extension. Label N marks the Nth result
  on stdout (JSON array index N−1). The maximum `--top` is 36. No file is written if nothing matches.
- `--paths-only` prints one path per line; `-0` separates exact paths with NUL bytes.
- Exit code `1` means no image met the threshold (default `0.25` for text, `0.60` for images).
  JSON stays `[]`. Check stderr for the closest score and path, even with `--quiet`. There is
  no closest image if the folder is empty or contains only reference images.
- For `visiongrep "at night" --image ref.jpg DIR --json`, both raw cosines (`image_score`
  and `text_score`) must meet their thresholds. The ranking `score` is their robust z-score sum.
  An explicit `--threshold` applies to both terms. Use `--threshold -1` to get the top candidates
  regardless of score.
- Progress, warnings and errors go to stderr only; `--quiet` suppresses progress.

Requests using the same index wait for one another, including during `--reindex`. A message
on stderr reports the wait unless `--quiet` is set.

A snippet to adapt for `AGENTS.md` or `CLAUDE.md`:

```markdown
To find images by content, use `visiongrep "<description>" <dir> --json --top 10`, or
`visiongrep --image <file> <dir> --json` for similar images.
For “more like these”, give several `--image` files.
For “like this, but …”, use `visiongrep "<what to change>" --image <file> <dir> --json`.
Add `--contact-sheet /tmp/sheet.png` and open the sheet to visually confirm matches by number.
Combine text ideas into one phrase instead of running separate queries.
Exit code 1 means no image matched.
Check stderr for the closest score and path. For text, retry with a different description
or `--threshold 0.2` before concluding nothing matches.
If that retry returns only unrelated images, the image is not in the folder. Say so; do not open
or scan images one by one to double-check.
Text scores are raw cosine similarities. Good text matches often score around 0.25–0.35.
Similar images typically score about 0.6 or higher. For several references, image_score is
the best cosine. For combined searches, read image_score and text_score for the raw cosines.
Use score only for ranking.
Never pass `--reindex`.
```

## Automatic shared server

Ordinary searches, `index`, and `--reindex` start a background server on demand. One server per
user, cache directory, and VisionGrep binary shares its loaded models and up to 1,024 text query
embeddings across folders. It also retains up to 512 MiB of indexed image vectors and path bytes
across recently searched folders. The server uses about 400–600 MiB for both loaded models and
exits after 10 minutes without requests.
Run `visiongrep server stop` to request shutdown. Active requests finish before the server exits.
To run it in the foreground, use `visiongrep server run`.

Use `--no-server` to run a search or `index` in-process. Searches with `--no-cache` or
`--verify-models` always run in-process. A search or indexing command also runs in-process if it
cannot reach the server.

`--timing` writes a JSON phase report to stderr, or to `--timing-file PATH`. A search served by the
shared server reports the server's phases plus connection and socket transport time, and its
`environment.execution` records `"mode": "shared_server"` and whether each model session was
already loaded. Add `--no-server` to time an in-process run.
When the folder is unchanged and the server can reuse an in-memory snapshot, it skips the SQLite
vector-loading phase.

For text searches, `environment.query_cache_state` reports `memory_hit` for the in-memory cache,
`hit` for SQLite, `miss` when the text model runs, or `not_applicable` when no query
embedding is needed. During ordinary searches, the server saves newly computed query embeddings
to SQLite after sending the response, so the write is outside the timing report.

## Index cache and reindexing

The default index is `.visiongrep.db` inside the searched directory. Repeated searches reuse
unchanged image embeddings; modification time and file size determine which images need updating.
Use `--index-path PATH` to choose another location, `--no-cache` to bypass the index, or `--reindex`
to rebuild it before returning search results. A custom index belongs to one search root.

VisionGrep serializes access to each index using an exclusive lock on its sibling `.lock` file.
This covers the full rebuild and database replacement during `--reindex`, including when other
VisionGrep processes use the same index. The OS releases the lock when the request ends or the
process exits. Leave the `.lock` file in place. Custom index paths may use symlinks. Hard-linked
databases and names ending in `.lock` are rejected.

## Development

```sh
cargo fmt --all --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1
```

The full test suite needs cached model artifacts. See [test setup and coverage](tests/README.md)
for preparation instructions and [benchmarks](benchmarks/README.md) for performance measurements.

## Releasing

Releases are built by [dist](https://opensource.axo.dev/cargo-dist/) from
`dist-workspace.toml`. Bump the version in `Cargo.toml`, update `CHANGELOG.md`, merge to `main`,
then push a matching tag such as `v0.6.1`. The release workflow builds the three target archives,
the shell installer and checksums, and publishes them as a GitHub release. Run `dist generate`
after changing the dist configuration or upgrading dist. The crate is not published to crates.io.
