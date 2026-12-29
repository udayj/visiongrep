---
name: visiongrep
description: Find images in a local folder by description, by example image, or both, with the visiongrep CLI. Use when the user wants to find, pick or gather photos or images from their own files, for example "find the photos of the lake", "more pictures like this one", "a hero image for the site from my photos", or "like this but at night".
---

# visiongrep

`visiongrep` ranks the images in a folder by how well they match a text description, one or
more reference images, or both. It runs CLIP locally. Use it instead of opening images one by
one; it is much faster and you only need to look at the few results it returns.

Check it is installed with `visiongrep --version`. If it isn't, tell the user and point them to
https://github.com/udayj/visiongrep. Don't install it without asking.

## Searching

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
# By description
visiongrep "a dog on a beach" --dir DIR --json --top 10

# By example: images that look like this one (the reference itself is left out)
visiongrep --image ref.jpg --dir DIR --json

# More like these: up to eight references
visiongrep --image a.jpg --image b.jpg --image c.jpg --dir DIR --json

# Like this, but different in one way
visiongrep "at night" --image ref.jpg --dir DIR --json
```

Put everything you want into one description, such as "red bicycle leaning on a brick wall",
rather than running separate queries for "red bicycle" and "brick wall".

If the query is also a subcommand name (`index`, `server`), put an option first:
`visiongrep --top 5 server --dir DIR`.

## First use of a folder

The first search of a folder embeds every image, and may also download about 375 MB of models.
For a few thousand photos that takes minutes. If the folder hasn't been searched before, run
`visiongrep index --dir DIR` first with a long timeout, ten minutes or more. If it gets cut off,
run the same command again and it carries on from where it stopped. After that a search takes
under a second.

## Reading the results

`--json` prints an array of `{"path", "score"}` objects, best first.

- Text-only search: `score` is a raw cosine similarity. Good matches are often 0.25 to 0.35.
  That's normal for CLIP; a score of 0.3 is not a weak match.
- Image-only search: similar images usually score about 0.6 or higher. With several references,
  `score` is the mean cosine and `image_score` is the best single one.
- Text plus image: `score` is only for ranking and isn't a cosine. Look at `image_score` and
  `text_score` for the raw similarities.

Scores tell you the order, not whether an image is right for the task. When the choice matters,
look at the images.

## Looking at the matches

Add `--contact-sheet /tmp/sheet.png` (up to `--top 36`) and open the PNG. Each image is labelled
with a number; label N is the Nth result, which is index N−1 in the JSON array. Use the sheet to
check and pick results instead of opening each file. Nothing is written when there are no
matches.

## When nothing matches

Exit code 1 means no image reached the threshold. The JSON is `[]`, and stderr gives the closest
score and path, like:

```text
no image reached the threshold 0.25; closest: 0.234 photos/IMG_0412.jpg
```

For a text search, try once more with a different description, or with `--threshold 0.2`. If
that still returns nothing relevant, tell the user the image doesn't seem to be in the folder.
Don't open or scan images one by one to double-check.

`--threshold -1` returns the top results regardless of score. It's useful when you want the best
candidates to look at, not when you need to know whether something is there.

Exit code 2 is an error: a bad argument, a missing folder, a failed model download. Read stderr.

## Search selected files

Use `--files0-from -` for NUL-separated paths on stdin or
`--files0-from list.bin` for a saved list. Relative paths use the current working directory.
A missing file, a directory or an empty entry in the list is an error (exit code 2); files with
unsupported extensions are skipped.
Without `-d`, each run re-embeds every listed image. Whenever all files resolve inside one
folder and you expect to run more than one query, add `-d DIR`. This reuses and updates the
folder's index for faster repeat searches while ranking only the listed files.

```sh
fd -0 -t f --changed-within 30d . ./photos | visiongrep "sunset" -d ./photos --files0-from - --json
fd -e jpg --changed-within 30d -0 . ./photos | visiongrep "outdoor portraits" --files0-from - --json
git ls-files -z -- '*.png' | visiongrep "settings screen" --files0-from - --json
fd -e jpg -0 . ./photos | visiongrep "people" --files0-from - --top 100 -0 |
  visiongrep "outdoor portraits" --files0-from - --top 10 --json
```

## Passing results on

- `--paths-only` prints one path per line.
- `-0` prints NUL-separated paths, safe for any filename: `visiongrep ... -0 | xargs -0 ...`
- `--json` piped through `jq` for your own filtering.

Progress and errors only go to stderr, so stdout is always just results. Add `--quiet` to hide
progress.

## Don't

- Don't pass `--reindex`. Changed images are picked up automatically, and a rebuild re-embeds
  the whole folder.
- Don't pass `--no-cache` or `--no-server` unless the user asks; they make searches slower.
- Don't delete `.visiongrep.db` or its `.lock` file in the searched folder. That's the index.
- visiongrep only finds images. Moving, renaming, editing or tagging them is up to you and the
  user, with their permission where it changes their files.
