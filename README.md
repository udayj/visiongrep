# visiongrep

visiongrep searches a folder of images by what is in them. You describe what you want, show it
an example, or do both, and it prints the closest matches.

```sh
visiongrep "a dog on a beach" --dir ./photos
```

It is written mainly for coding agents such as Claude Code and Codex, though it works just as
well by hand. An agent is good at knowing what it wants (a cover photo for a site, more pictures
like the three already in a mood board) and bad at opening four thousand files to find them.
visiongrep does the finding and leaves the choosing to the agent.

Results are printed to stdout as plain text, JSON or NUL-separated paths, so they can go
straight into `jq`, `xargs`, `cp` or anything else. It can also read a NUL-separated file list,
from `fd`, `git ls-files` or an earlier visiongrep search, and rank only those images. Progress
and errors go to stderr. Exit code 1 means nothing matched and 2 means something went wrong.

The CLIP models run on your machine. The initial download is about 433 MB on macOS
and 376 MB on Linux. After that, searches work offline.

## Install

Prebuilt binaries are available for Apple Silicon macOS and Linux (x86_64 and arm64, glibc 2.39
or newer, such as Ubuntu 24.04). Intel Macs are not supported because ONNX Runtime publishes no
prebuilt CPU binaries for them. To install the latest release into `~/.cargo/bin`:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/udayj/visiongrep/releases/latest/download/visiongrep-installer.sh | sh
```

To build from a checkout, run `cargo build --release` and use `./target/release/visiongrep`. You
need Rust 1.89 or newer and a C compiler. The optimized build takes several minutes.

## Examples

```sh
visiongrep "a dog on a beach" --dir ./photos
visiongrep --image ./reference.jpg --dir ./photos
visiongrep "at night" --image ./reference.jpg --dir ./photos
visiongrep "a dog on a beach" --dir ./photos --contact-sheet ./sheet.png
```

The first search of a folder is slow because every image has to be embedded. The embeddings are
saved in `.visiongrep.db` inside the folder, so later searches only have to embed the query.

Some ways to use the output:

Picking a cover photo. Ask for a dozen candidates and a contact sheet. The images on the sheet
are numbered in the same order as the results, so whoever looks at it, you or an agent, can say
"number 4" and get the path back.

```sh
visiongrep "wide landscape, dark sky, empty space at the top" --dir ./photos \
  --top 12 --json --contact-sheet /tmp/sheet.png
```

Filling out a mood board. Pass the pictures you already have and copy out what comes back:

```sh
mkdir -p board
visiongrep --image a.jpg --image b.jpg --image c.jpg --dir ./archive --top 30 -0 |
  xargs -0 -I{} cp {} ./board/
```

Choosing your own cutoff. `--threshold -1` turns off the built-in threshold and `jq` does the
filtering instead:

```sh
visiongrep "receipts or invoices" --dir ./scans --top 50 --threshold -1 --json |
  jq -r '.[] | select(.score > 0.22) | .path'
```

## Using it from an agent

Any agent that can run shell commands can use visiongrep. The skill in
[skills/visiongrep/SKILL.md](skills/visiongrep/SKILL.md) explains to the agent when to reach for
it, how to read the scores and what to do when nothing matches. To install it, copy the
`skills/visiongrep` folder into your agent's skills directory, for example `~/.claude/skills/` for
Claude Code or `~/.codex/skills/` for Codex.

If your agent doesn't load skills, a few lines in `AGENTS.md` or `CLAUDE.md` cover the essentials:

```markdown
To find images by content, run `visiongrep "<description>" --dir <dir> --json --top 10`.
For images similar to a file, run `visiongrep --image <file> --dir <dir> --json`. For "more like
these", pass several `--image` files. For "like this, but ...", combine text and `--image`.
Add `--contact-sheet /tmp/sheet.png` and look at the sheet to check matches by number.
To search only some files, pipe NUL-separated paths (`fd -0`, `git ls-files -z`) into
`--files0-from -`, and add `--dir <dir>` when they all sit inside one folder.
Exit code 1 means nothing matched. Read the closest score on stderr, then retry once with a
different description or `--threshold 0.2`. If that still turns up nothing relevant, say the
image isn't there; don't open images one by one. Never pass `--reindex`.
```

Index the folder first. The first use of a folder downloads the models and embeds every image.
For a few thousand photos that takes minutes, which is longer than most agents will wait for a
command. Run `visiongrep index --dir DIR` yourself before handing the folder over, or tell the agent to
run it with a long timeout. If it gets cut off, running it again picks up where it stopped. After
that a new query takes well under a second and a repeated one a few milliseconds.

What the output looks like:

- `--json` prints an array of `{"path": ..., "score": ...}` objects, best match first. Searches
  with several `--image` files, or with text and `--image`, add `image_score`. The combined
  search also adds `text_score`.
- `--contact-sheet PATH` writes a PNG whatever the extension. Label N is the Nth result on stdout,
  which is index N−1 in the JSON array. `--top` can go up to 36 with a sheet. Nothing is written
  if nothing matches.
- `--paths-only` prints one path per line. `-0` separates exact paths with NUL bytes.
- Exit code 1 means no image met the threshold. The JSON is `[]` and stderr names the closest
  score and path, even with `--quiet`. There is no closest image if the folder is empty or holds
  only the reference images.
- Progress, warnings and errors only ever go to stderr. `--quiet` turns progress off.

visiongrep finds and ranks images. It doesn't tag, move, rename or edit them, keep a photo
library, or call a language model. That's the agent's job, or the job of the rest of your shell.

## Search options

Use `--dir` (or `-d`) for the directory in both search and index commands. The only
positional search argument is the text query.

```text
visiongrep [OPTIONS] <QUERY> --dir <DIR>
visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR>
visiongrep [OPTIONS] <QUERY> --files0-from <FILE>
visiongrep [OPTIONS] --image <FILE> [QUERY] --files0-from <FILE>
visiongrep [OPTIONS] <QUERY> --dir <DIR> --files0-from <FILE>
visiongrep [OPTIONS] --image <FILE> [QUERY] --dir <DIR> --files0-from <FILE>
visiongrep index --dir <DIR> [OPTIONS]
```

```sh
visiongrep "sunset" --dir ./photos --top 10 --threshold 0.3
visiongrep "sunset" --dir ./photos --json
visiongrep --image a.jpg --image b.jpg --dir ./photos --json
visiongrep "at night" --image ref.jpg --dir ./photos --json
visiongrep "sunset" --dir ./photos --paths-only
visiongrep "sunset" --dir ./photos --top 12 --contact-sheet ./sheet.png
visiongrep "sunset" --dir ./photos --index-path ./photos.db
visiongrep "sunset" --dir ./photos --no-cache
visiongrep --help
```

By default you get up to five results. Text searches need a cosine similarity of at least `0.25`
and image searches at least `0.60`. `--threshold` overrides either one. When nothing reaches the
threshold, stderr shows the closest score and path, even with `--quiet`:

```text
no image reached the threshold 0.6; closest: 0.552 ./photos/IMG_1.jpg
```

Text scores are lower than you might expect. A good text match often lands between 0.25 and 0.35,
while similar images usually score about 0.6 or higher.

### Search a file list with `--files0-from`

Use `--files0-from list.bin` to rank NUL-separated paths, or
`--files0-from -` to read them from stdin. Use `-0` to pass matches to another search.

```sh
fd -0 -t f --changed-within 30d . ./photos | visiongrep "sunset" -d ./photos --files0-from - --json
fd -e jpg --changed-within 30d -0 . ./photos | visiongrep "outdoor portraits" --files0-from - --json
git ls-files -z -- '*.png' | visiongrep "settings screen" --files0-from - --json
fd -e jpg -0 . ./photos | visiongrep "people" --files0-from - --top 100 -0 |
  visiongrep "outdoor portraits" --files0-from - --top 10 --json
```

Relative paths start in the current working directory. If several paths resolve to the same
file, the first spelling appears in results. Missing files, directories and empty entries are
errors. Unsupported extensions are skipped.

List searches run in-process. Without `-d`, they re-embed every listed image on every run.
Add `-d DIR` to reuse and update DIR's index for faster repeat searches. Every path must
resolve inside DIR. Only listed images are ranked. A full directory search cleans up deleted files.

### Several reference images

You can pass `--image` up to eight times. Results are ranked by their mean cosine similarity to
the distinct references. A result passes if any one reference reaches the threshold, and with
several references the JSON reports that best cosine as `image_score`. The `score` shown, in text
output too, is the mean, so it can be below the threshold for an image that passed. There is no
way to exclude images that look like an "unlike" example. We tried it and it didn't improve the
benchmark results.

### Text and an image together

For "like this, but at night", run `visiongrep "at night" --image ref.jpg --dir ./photos`. A result has
to meet both the text and the image threshold. An explicit `--threshold` sets both to the same
value, and `--threshold -1` returns the top candidates whatever they score.

Combined searches are ranked by the sum of two robust z-scores, one for the text cosine and one
for the image cosine (the mean across references). Each term is
`(value - median) / (1.4826 × MAD)`, where MAD is the median absolute deviation. Both statistics
are taken over every candidate before filtering, leaving out the references. A term with zero MAD
counts as zero. Text output and JSON report the sum as `score`. It isn't a cosine and has no fixed
range; in a small folder it can reach about 10. The JSON also includes the raw cosines as
`image_score` (best across references) and `text_score`.

### Other details

`--contact-sheet PATH` saves the matches as a numbered PNG grid alongside the normal output, with
label N for the Nth result. It allows `--top` up to 36 and writes nothing when no image matches.

`--null` (or `-0`) prints exact paths separated by NUL bytes. `--quiet` hides progress.

If your query is also the name of a subcommand, put an option before it:
`visiongrep --top 5 server --dir ./photos`.

Exit codes are `0` for matches, `1` for no matches and `2` for an operational or argument error.

## Index a folder ahead of time

```sh
visiongrep index --dir ./photos
```

`index` downloads any missing models, embeds new or changed images and prepares the models
without running a query. Afterwards the first search only has to embed its query.
It accepts `--index-path PATH` and `--quiet`, exits `0` on success and `2` on error, and writes
nothing to stdout. You can run it again at any time. Unchanged images are skipped.

Use `visiongrep index --dir ./photos --timing` to measure indexing in-process, including
database writes. The JSON report goes to stderr. Add `--timing-file PATH` to save it instead.

Progress is saved every 256 images, so an interrupted `index` or search carries on where it
stopped when you run it again. An interrupted model download starts that file over. When stderr
isn't a terminal, progress is printed as `Indexed N/TOTAL images` lines instead of a bar.

## Supported formats

visiongrep searches folders recursively and doesn't follow symbolic links. It reads JPEG, PNG,
WebP, BMP, GIF and TIFF, and on macOS also HEIC and HEIF (`.heic`, `.heif`, `.hif`). For a GIF it
uses the first frame and for a TIFF the first page.

Camera RAW files (`.cr2`, `.nef`, `.arw`, `.dng`, `.rw2`, `.pef`, `.raf`, `.cr3`) are searched
through their embedded JPEG preview. Files whose preview is smaller than 256 pixels on the short
edge are skipped.

## Models

The models are downloaded on first use into `$XDG_CACHE_HOME/visiongrep/models/`, or
`~/.cache/visiongrep/models/` if `XDG_CACHE_HOME` is unset or empty. Once they are there,
searches run offline.

On Apple Silicon, visiongrep uses native Core ML to run the FP16 DataComp CLIP vision
model (176 MB). Core ML can use the Neural Engine, GPU and CPU. On an M4 Pro the
compute plan preferred the Neural Engine for every compute operation. The first run
compiles the model for your Mac, which takes a few seconds. Switching from the INT8
model causes existing indexes to re-embed their images once on next use.

On Linux, visiongrep uses the dynamic INT8 ONNX vision model (119 MB). The final projection
and first transformer block stay in FP32. On both platforms the FP32 ONNX text model
and tokenizer add about 257 MB. The text model processes only the query's own tokens.

Visiongrep keeps compiled Core ML models and optimized ONNX graphs in `models/optimized/`.
A macOS update triggers recompilation. If the cache is unwritable, Core ML can load a
temporary compilation. Deleting this directory causes the models to be prepared again on
next use. `--no-cache` skips the SQLite index but still uses cached models.

## Shared server

Searches, `index` and `--reindex` start a background server when they need one. There is one
server per user, cache directory and visiongrep binary. It keeps both models loaded, remembers up
to 1,024 text query embeddings across folders, and holds up to 512 MiB of image vectors and paths
for recently searched folders. It uses about 400 to 600 MiB with both models loaded and exits
after 10 minutes without requests. The same server can search other folders while an indexing
job is running.

`visiongrep server stop` asks it to shut down once active requests finish.
`visiongrep server run` runs it in the foreground.

`--no-server` runs a search or `index` in-process. Searches with `--files0-from`, `--no-cache` or
`--verify-models` always run in-process, and so does any command that can't reach the server.

`--timing` writes a JSON report of where the time went to stderr, or to `--timing-file PATH`. A
search answered by the server reports the server's phases plus connection and socket transfer
time, and `environment.execution` records `"mode": "shared_server"` and whether each model was
already loaded. Add `--no-server` to time an in-process run. When the folder hasn't changed and
the server still has it in memory, the SQLite vector-loading phase is skipped.

For text searches, `environment.query_cache_state` is `memory_hit` for the in-memory cache, `hit`
for SQLite, `miss` when the text model had to run, or `not_applicable` when no query embedding
was needed. The server saves new query embeddings to SQLite after it has sent the response, so
that write doesn't show up in the timing report.

## Index file and reindexing

By default the index is `.visiongrep.db` inside the searched folder. Unchanged images are reused
between searches; an image is re-embedded when its modification time or size changes. Use
`--index-path PATH` to keep the index somewhere else, `--no-cache` to skip it, or `--reindex` to
rebuild it before searching. A custom index belongs to one search root.

Each index has a sibling `.lock` file, and visiongrep holds an exclusive lock on it for the length
of a request, including the full rebuild during `--reindex`. This also covers other visiongrep
processes using the same index. Requests on the same index wait their turn, and stderr says so
unless `--quiet` is set. The OS releases the lock when the request ends or the process exits.
Leave the `.lock` file where it is. Custom index paths may be symlinks, but hard-linked databases
and names ending in `.lock` are rejected.

## Development

```sh
cargo fmt --all --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1
```

The full test suite needs the models cached. See [test setup and coverage](tests/README.md) for
how to prepare them, and [benchmarks](benchmarks/README.md) for performance measurements.

## Releasing

Releases are built by [dist](https://opensource.axo.dev/cargo-dist/) from
`dist-workspace.toml`. Bump the version in `Cargo.toml`, update `CHANGELOG.md`, merge to `main`,
then push a matching tag such as `v0.7.0`. The release workflow builds the three target archives,
the shell installer and checksums, and publishes them as a GitHub release. Run `dist generate`
after changing the dist configuration or upgrading dist. The crate is not published to crates.io.
