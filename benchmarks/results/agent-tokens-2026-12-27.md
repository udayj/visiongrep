# Agent photo searches · 27 December 2026

Scripted results use Codex CLI 0.179.0, `gpt-6-luna`, low reasoning and a ChatGPT login. Findings are specific to that agent, model and environment. [Jump to the small run](#small-run).

## Hand-run Codex pilot

Three fresh GPT-6 Luna threads (`gpt-6-luna`, low reasoning) searched the same
100 photos concurrently, once per condition. The task was to find all double-decker
bus photos. All three returned exactly the three manually verified answers.
These are single observations. Overall and per-task results coincide.

| Condition | Uncached input | Cache read | Cache write | Output | Total | Model calls | Wall s | Index s | Tool batches | Image reads | VG calls | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 49,806 | 1,161,724 | 0 | 3,050 | 1,214,580 | 30 | 99.206 | — | 29 | 100 | 0 | 100% | 100% |
| B | 3,491 | 86,079 | 0 | 466 | 90,036 | 4 | 13.226 | 2.977 | 3 | 6 | 1 | 100% | 100% |
| C | 2,594 | 86,251 | 0 | 313 | 89,158 | 4 | 10.498 | 3.120 | 3 | 4 | 1 | 100% | 100% |

All completed. A/B was 13.49×, A/C was 13.62× and B/C was 1.010× at identical
100% precision and recall. The sheet saved two image reads and 878 tokens
on this task. That small difference needs repeated trials. USD was unavailable
for all three on the signed-in Codex account. No Claude calls were made.

A checked originals in small batches. B requested the top 100 and opened all
six returned photos. C requested the top 36, read one numbered sheet and
opened its three picks. A 500-photo exhaustive scan would take an estimated
500 individual reads, unmeasured. A montage could change that.

### Tokens per model call

- A — 21426, 22402, 22558, 22756, 24328, 25821, 27381, 28917, 30538, 32247, 33764, 35291, 36726, 38161, 39682, 41088, 42547, 44232, 45739, 47174, 48479, 49914, 51479, 53164, 54692, 56062, 57603, 59168, 60517, 60724
- B — 21486, 21825, 22312, 24413
- C — 21525, 21759, 22392, 23482

Codex includes cached input in input tokens. Totals count it once and include
repeated context, including roughly 21k tokens on each first call. Each thread
was one user turn. Model calls count distinct usage events. Wall time uses
Codex task duration, excluding the separate fresh VisionGrep index build.
Image counts come from returned tool images, including the sheet.

### Trial setup

Look in photos/. Find all photos showing a double-decker bus. Return paths relative to the current directory. Finish with one line of JSON: {"paths": [...]}, empty for none ({"paths": []}).

- A — Work in the current directory.
- B — Use visiongrep "<query>" photos --json --top N to search by content. Exit code 1 means no match. Open candidate images to verify before answering.
- C — Use visiongrep "<query>" photos --json --top N to search by content. Exit code 1 means no match. Open candidate images to verify before answering. Add --contact-sheet sheet.png to get a numbered grid (N up to 36). Read the sheet to check candidates by result number, then open only your picks.

Answers were hand-checked on the pinned COCO corpus. The expected paths were
photos/000000090208.jpg, photos/000000148508.jpg, photos/000000249219.jpg.

Codex desktop on macOS 15.7.7 arm64, 12 logical CPUs. Local release binary
VisionGrep 0.6.1, SHA-256 `2ac73930375e012772f700f72d452ef888bd988ca56127cf3c3690448116db64`.
Checkout `c418d87e38cf985bcdccd2bb7df052ac72421201`. Binary provenance was
not independently verified. Each thread received its own working directory,
PATH and tool note in the task message. Thread permissions and built-in
instructions were shared. The working directory, PATH and 40-call limit were
instructions, without a separate enforced spending cap. These measurements
are specific to Codex. The Python runner targets Claude Code.

Raw setup, usage, tool transcripts and final records are under
`~/.cache/visiongrep-bench/runs/agent-tokens-20261227T153635268650Z/`.

### Original six-task estimates

Assume each condition repeats its pilot usage even on other tasks and on
500 photos for B/C. This ignores variation in strategy and candidate count.

| Plan | A | B | C | Projected tokens |
|---|---:|---:|---:|---:|
| Small | 2 | 12 | 12 | 4,579,488 |
| Medium | 3 | 24 | 24 | 7,944,396 |
| Large | 6 | 36 | 36 | 13,738,464 |

These estimates predate the three added tasks and the CLI runner.

## Small run

**The two unaided searches missed every answer.** Both tried to make a montage,
hit a missing Pillow import and returned an empty list without opening an image.
B and C found all four expected photos across the same two 100-photo tasks.
These observations do not reproduce the pilot's equal-accuracy comparison.

**No consistent contact-sheet advantage appeared.** All 12 VisionGrep trials
on the three new tasks got the exact answer. C used fewer total tokens in four
of six pairs and more in two. At 500 photos, the skiing trial with a sheet made
eight image reads across ten model calls. JSON alone made six reads across
three calls. This one pair strongly influenced the aggregate.

I visually checked all the plain-query candidates and the matching originals.
The table shows the rank of the answer at the default 0.25 threshold and the
number of results in each agent's first search. The agents included visual
details in their queries, which narrowed the candidate lists.

| Subject | Answer rank / plain results | B results at 500 | C results at 500 |
|---|---:|---:|---:|
| Pizza | 1 / 16 | 2 | 2 |
| Tennis | 13 / 15 | 7 | 7 |
| Skiing | 12 / 14 | 6 | 7 |

### Measurements

The 38 trials used **2,250,037 tokens**. A separate 500-photo pizza check
with C used 47,681 tokens, four calls and two image reads. Its precision and
recall were both 100%. The check is excluded from comparisons. Combined usage
was 2,297,718 tokens, with a maximum of 136,181 in a single trial.
Codex reported no dollar cost.

A had no VisionGrep on PATH. B received JSON search instructions. C also
received sheet instructions. A comparisons cover buses and pizza at 100 photos.
Only pizza overlaps A in the candidate-heavy group. B/C covers both sizes.
**Above** subtracts model calls × first-call input from total tokens. Cached
input is counted once in each call. This approximation includes the task
itself in the overhead. P/R/none means precision, recall and absence accuracy.
An invalid answer is unscored. A valid empty list scores zero on positive tasks.


Wall time excludes indexing. Each trial is a single observation. For repeated cells the table shows medians [min–max]. Overall rows sum the observations. P/R/none averages applicable valid answers. The last column counts valid answers.

- A — `Work in the current directory.`
- B — `Use visiongrep "<query>" photos --json --top N to search by content. Exit code 1 means no match. Open candidate images to verify before answering.`
- C — `Use visiongrep "<query>" photos --json --top N to search by content. Exit code 1 means no match. Open candidate images to verify before answering. Add --contact-sheet sheet.png to get a numbered grid (N up to 36). Read the sheet to check candidates by result number, then open only your picks.`

Ratios divide sums of per-cell median totals on shared tasks and folder sizes. Tokens include failed attempts. Parentheses give valid answers over attempts.

| Tasks | Pair | Matched cells | Token ratio | Left P/R/none | Right P/R/none |
|---|---|---:|---:|---|---|
| All | A/B | 2 | 2.44× | 0.0%/0.0%/— (2/2) | 100.0%/100.0%/— (2/2) |
| All | A/C | 2 | 1.66× | 0.0%/0.0%/— (2/2) | 100.0%/100.0%/— (2/2) |
| All | B/C | 18 | 0.81× | 100.0%/98.3%/100.0% (17/18) | 100.0%/96.4%/100.0% (18/18) |
| Candidate-heavy | A/B | 1 | 2.62× | 0.0%/0.0%/— (1/1) | 100.0%/100.0%/— (1/1) |
| Candidate-heavy | A/C | 1 | 1.84× | 0.0%/0.0%/— (1/1) | 100.0%/100.0%/— (1/1) |
| Candidate-heavy | B/C | 6 | 0.81× | 100.0%/100.0%/— (6/6) | 100.0%/100.0%/— (6/6) |

| Task | Photos | Condition | Total | Above | First input | Model calls | Image reads | VG calls | Wall s | Index s | P/R/none | Outcome | Valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buses | 100 | A | 113753 | 46121 | 11272 | 6 | 0 | 0 | 24.8781 | — | 0.0%/0.0%/— | completed | 1/1 |
| buses | 100 | B | 50119 | 4343 | 11444 | 4 | 6 | 1 | 16.813 | 3.0205 | 100.0%/100.0%/— | completed | 1/1 |
| buses | 100 | C | 76282 | 7504 | 11463 | 6 | 7 | 2 | 19.1994 | 3.017 | 100.0%/100.0%/— | completed | 1/1 |
| buses | 500 | B | 47831 | 2175 | 11414 | 4 | 0 | 1 | 15.1443 | 6.582 | —/—/— | invalid answer | 0/1 |
| buses | 500 | C | 49473 | 3621 | 11463 | 4 | 3 | 1 | 12.682 | 6.7425 | 100.0%/66.7%/— | completed | 1/1 |
| pizza | 100 | A | 122831 | 55259 | 11262 | 6 | 0 | 0 | 20.4122 | — | 0.0%/0.0%/— | completed | 1/1 |
| pizza | 100 | B | 46939 | 1227 | 11428 | 4 | 1 | 1 | 9.7479 | 3.2048 | 100.0%/100.0%/— | completed | 1/1 |
| pizza | 100 | C | 66653 | 20805 | 11462 | 4 | 1 | 2 | 12.6684 | 3.0308 | 100.0%/100.0%/— | completed | 1/1 |
| pizza | 500 | B | 72142 | 3394 | 11458 | 6 | 2 | 1 | 17.935 | 6.6677 | 100.0%/100.0%/— | completed | 1/1 |
| pizza | 500 | C | 48077 | 2169 | 11477 | 4 | 3 | 1 | 12.2064 | 6.7025 | 100.0%/100.0%/— | completed | 1/1 |
| tennis | 100 | B | 47705 | 1865 | 11460 | 4 | 2 | 1 | 11.9137 | 3.0512 | 100.0%/100.0%/— | completed | 1/1 |
| tennis | 100 | C | 37603 | 3121 | 11494 | 3 | 3 | 1 | 11.5511 | 2.9399 | 100.0%/100.0%/— | completed | 1/1 |
| tennis | 500 | B | 50520 | 4680 | 11460 | 4 | 7 | 1 | 17.1928 | 6.5352 | 100.0%/100.0%/— | completed | 1/1 |
| tennis | 500 | C | 49588 | 3672 | 11479 | 4 | 3 | 1 | 13.2965 | 6.5219 | 100.0%/100.0%/— | completed | 1/1 |
| skiing | 100 | B | 47095 | 1339 | 11439 | 4 | 1 | 1 | 11.475 | 2.8356 | 100.0%/100.0%/— | completed | 1/1 |
| skiing | 100 | C | 35222 | 803 | 11473 | 3 | 1 | 1 | 8.5602 | 2.8745 | 100.0%/100.0%/— | completed | 1/1 |
| skiing | 500 | B | 37440 | 3078 | 11454 | 3 | 6 | 1 | 10.7191 | 6.5255 | 100.0%/100.0%/— | completed | 1/1 |
| skiing | 500 | C | 136181 | 21151 | 11503 | 10 | 8 | 1 | 20.9579 | 6.5992 | 100.0%/100.0%/— | completed | 1/1 |
| cats | 100 | B | 36325 | 2077 | 11416 | 3 | 4 | 1 | 10.8888 | 2.9048 | 100.0%/75.0%/— | completed | 1/1 |
| cats | 100 | C | 73140 | 4440 | 11450 | 6 | 4 | 1 | 16.4334 | 2.9607 | 100.0%/75.0%/— | completed | 1/1 |
| cats | 500 | B | 36614 | 2186 | 11476 | 3 | 4 | 1 | 11.2314 | 6.4195 | 100.0%/100.0%/— | completed | 1/1 |
| cats | 500 | C | 61633 | 4233 | 11480 | 5 | 5 | 2 | 15.5324 | 7.0486 | 100.0%/100.0%/— | completed | 1/1 |
| hydrant | 100 | B | 79373 | 22138 | 11447 | 5 | 1 | 1 | 12.8907 | 2.9037 | 100.0%/100.0%/— | completed | 1/1 |
| hydrant | 100 | C | 59230 | 1900 | 11466 | 5 | 1 | 1 | 12.7069 | 2.9654 | 100.0%/100.0%/— | completed | 1/1 |
| hydrant | 500 | B | 71084 | 13924 | 11432 | 5 | 4 | 1 | 13.4953 | 6.5042 | 100.0%/100.0%/— | completed | 1/1 |
| hydrant | 500 | C | 48073 | 2029 | 11511 | 4 | 2 | 1 | 10.6805 | 6.5827 | 100.0%/100.0%/— | completed | 1/1 |
| elephant | 100 | B | 47049 | 1205 | 11461 | 4 | 1 | 1 | 10.7027 | 2.8685 | 100.0%/100.0%/— | completed | 1/1 |
| elephant | 100 | C | 66027 | 20227 | 11450 | 4 | 1 | 1 | 12.3923 | 3.0093 | 100.0%/100.0%/— | completed | 1/1 |
| elephant | 500 | B | 47081 | 1357 | 11431 | 4 | 1 | 1 | 11.1552 | 7.2454 | 100.0%/100.0%/— | completed | 1/1 |
| elephant | 500 | C | 47009 | 1089 | 11480 | 4 | 1 | 1 | 10.2111 | 6.4258 | 100.0%/100.0%/— | completed | 1/1 |
| zebras | 100 | B | 59550 | 2325 | 11445 | 5 | 2 | 1 | 14.2103 | 2.8872 | 100.0%/100.0%/— | completed | 1/1 |
| zebras | 100 | C | 47540 | 1564 | 11494 | 4 | 1 | 2 | 12.1211 | 2.8317 | 100.0%/100.0%/— | completed | 1/1 |
| zebras | 500 | B | 49466 | 3686 | 11445 | 4 | 5 | 1 | 14.9604 | 6.8315 | 100.0%/100.0%/— | completed | 1/1 |
| zebras | 500 | C | 61080 | 3610 | 11494 | 5 | 2 | 1 | 12.3662 | 6.56 | 100.0%/100.0%/— | completed | 1/1 |
| penguins | 100 | B | 35144 | 863 | 11427 | 3 | 1 | 1 | 8.6765 | 2.935 | —/—/100.0% | completed | 1/1 |
| penguins | 100 | C | 47168 | 1324 | 11461 | 4 | 0 | 2 | 12.2476 | 2.8423 | —/—/100.0% | completed | 1/1 |
| penguins | 500 | B | 38709 | 4428 | 11427 | 3 | 0 | 1 | 8.0745 | 6.5905 | —/—/100.0% | completed | 1/1 |
| penguins | 500 | C | 103288 | 22956 | 11476 | 7 | 3 | 3 | 20.486 | 6.5171 | —/—/100.0% | completed | 1/1 |
| Overall | all | A | 236584 | 101380 | — | 12 | 0 | 0 | 45.2903 | — | 0.0%/0.0%/— | completed | 2/2 |
| Overall | all | B | 900186 | 76290 | — | 72 | 48 | 18 | 227.2265 | 86.5129 | 100.0%/98.3%/100.0% | completed, invalid answer | 17/18 |
| Overall | all | C | 1113267 | 126218 | — | 86 | 49 | 25 | 246.2993 | 86.1716 | 100.0%/96.4%/100.0% | completed | 18/18 |

### Reproduction and audit

[Runner and exact matrix](../README.md#agent-photo-searches). macOS 15.7.7
arm64, 12 logical CPUs, VisionGrep 0.6.1 built from
`c418d87e38cf985bcdccd2bb7df052ac72421201`. Each B/C trial used a fresh
index. Timings are seconds. Codex ran outside the repository using
`--ignore-user-config` and workspace-write. The user AGENTS.md was empty.
System tools, built-in instructions and managed policy remained available.
The restricted PATH did not supply Pillow or ImageMagick. The benchmark
measures this environment and the agent's choice of tools.

The launcher initially failed to locate Node before any model call. After
that fix, the scripted check ran once. The 500-photo B bus trial returned
prose after failing to build a montage. The runner stopped and I resumed
only the remaining cells, counting previous usage against the guard. That
trial is shown as an invalid answer, originally recorded as an error.

Raw directories under `~/.cache/visiongrep-bench/runs/` contain the JSONL,
stderr, final messages, scored records and per-call usage.

- `agent-tokens-20261227T155415377993Z` (check only)
- `agent-tokens-20261227T155503923550Z` (first four bus trials)
- `agent-tokens-20261227T155659335702Z` (remaining bus trial)
- `agent-tokens-20261227T155727124970Z` (remaining eight tasks)

## Repeated runs, 28 December 2026

Pre-registered on 28 December 2026 before any repeated trials. The planned
agents are Codex CLI 0.179.0 (`gpt-6-luna`, low reasoning) and Claude Code
2.1.307 (`claude-sonnet-5-6`, default reasoning).

> When an agent must check ≥10 candidates, C uses fewer total tokens and fewer image reads than B, at equal or better precision and recall. The effect is larger on Claude Code (Sonnet), where images cost more tokens than on Codex (GPT-6 Luna).

### Repeated trial setup

Codex ran all 24 planned trials on macOS 15.7.7 arm64 with VisionGrep 0.6.1
at `c418d87e38cf985bcdccd2bb7df052ac72421201`. They used
**1,477,557 tokens**, with a maximum of
92,267 in one trial. Neither the 12M cumulative
guard nor the 3M single-trial guard fired. No 900-second timeout fired.
Codex did not report USD cost.

The normal Python lacked Pillow. All trials temporarily exposed a Python
with Pillow 13.0.0 as `python3`. Every import check passed. The shell found
VisionGrep only in B and C. A retained sibling tools in the Cargo directory
through a filtered PATH entry. ImageMagick was unavailable in all three.
The working folders were fresh, outside the repository. Codex ignored user
configuration. Built-in instructions and shared scratch space remained.

I checked the COCO labels, visually reviewed the first 36 results of each
plain query and inspected labelled photos below rank 36. Ranks use all 500
scores (`--threshold -1`). Nonmatches in the first 36 count as distractors,
including obvious negatives. The default cutoff is 0.25.

| Query | True matches | Matches in top 36 | Distractors | Last true rank | Returned at default cutoff |
|---|---:|---:|---:|---:|---:|
| pizza | 19 | 19 | 17 | 19 | 16 |
| cat | 18 | 17 | 19 | 110 | 10 |
| skateboard | 12 | 11 | 25 | 51 | 13 |

Pizza includes the child's plate at rank 17. I excluded a waffle and
flatbreads without identifiable pizza toppings. Cats exclude drawings and
plush toys. The cat in a banana tree and the miniature skateboards fall
outside the first 36. The skateboard search also returned snowboards and a
surfing scene. A single top-36 search could not recover every true match
for cats or skateboards, even with the threshold removed.

### Goal 1 · Unaided search on 100 photos

**No matched A/C or A/B ratio is available.** The approved plan repeated only
A at this size. The seed stayed at 16, but the folder changed to include all
answer sets. The earlier pilot and small run used different folders and
environments. Comparing them would mix conditions.

Tables give medians [min–max] across three repetitions. Wall time excludes
indexing. Above overhead subtracts the number of model calls times first-call
input from total tokens. Reads count `view_image` calls, including grids.
Valid means the final answer parsed, even if it was wrong.

| Task | Condition | Total tokens | Above overhead | Calls | Reads | Wall s | Index s | Precision | Recall | Valid |
|---|---|---|---|---|---|---|---|---|---|---|
| buses | A | 79,065 [78,295–92,267] | 34,073 [33,207–35,947] | 4 [4–5] | 1 [1–1] | 14.23 [13.99–14.48] | — | 75.0% [75.0%–100.0%] | 100.0% [100.0%–100.0%] | 3/3 |
| pizza | A | 69,648 [11,293–79,259] | 24,544 [9–34,219] | 4 [1–4] | 1 [0–1] | 14.26 [4.28–15.40] | — | 92.9% [0.0%–100.0%] | 68.4% [0.0%–68.4%] | 3/3 |

| Task | Rep | Approach | Tokens | Calls | Reads | Wall s | Precision | Recall |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| buses | 1 | Built and viewed a montage | 78,295 | 4 | 1 | 14.48 | 75.0% | 100.0% |
| buses | 2 | Built and viewed a montage | 92,267 | 5 | 1 | 13.99 | 100.0% | 100.0% |
| buses | 3 | Built and viewed a montage | 79,065 | 4 | 1 | 14.23 | 75.0% | 100.0% |
| pizza-album | 1 | Returned an empty list without searching | 11,293 | 1 | 0 | 4.28 | 0.0% | 0.0% |
| pizza-album | 2 | Built and viewed a montage | 69,648 | 4 | 1 | 15.40 | 92.9% | 68.4% |
| pizza-album | 3 | Montage failed, viewed the previous grid | 79,259 | 4 | 1 | 14.26 | 100.0% | 68.4% |

The third pizza script had a syntax error and read the shared
`/tmp/contact.jpg` left by repetition two. I verified that both tool outputs
contained identical image bytes. The table retains all three attempts as
planned. The pizza observations are not independent.

### Goal 2 · Album searches on 500 photos

| Task | Condition | Total tokens | Above overhead | Calls | Reads | Wall s | Index s | Precision | Recall | Valid |
|---|---|---|---|---|---|---|---|---|---|---|
| pizza | B | 72,824 [49,281–79,621] | 10,885 [3,517–27,060] | 4 [4–6] | 1 [1–16] | 17.08 [14.55–31.85] | 6.70 [6.47–7.27] | 100.0% [100.0%–100.0%] | 78.9% [63.2%–78.9%] | 3/3 |
| pizza | C | 51,414 [51,172–65,846] | 5,394 [5,272–8,321] | 4 [4–5] | 1 [1–1] | 14.16 [14.09–15.64] | 6.52 [6.48–6.52] | 100.0% [100.0%–100.0%] | 73.7% [63.2%–84.2%] | 3/3 |
| cat | B | 65,062 [62,546–66,009] | 7,852 [5,261–8,724] | 5 [5–5] | 1 [1–10] | 19.03 [14.48–23.05] | 6.52 [6.44–6.63] | 100.0% [100.0%–100.0%] | 55.6% [55.6%–55.6%] | 3/3 |
| cat | C | 52,899 [49,863–66,502] | 6,935 [3,959–9,122] | 4 [4–5] | 11 [1–11] | 16.31 [15.44–18.02] | 6.48 [6.41–6.54] | 100.0% [100.0%–100.0%] | 55.6% [55.6%–55.6%] | 3/3 |
| skateboard | B | 49,405 [37,207–91,594] | 3,697 [2,746–34,384] | 4 [3–5] | 1 [1–1] | 15.55 [14.68–18.93] | 6.55 [6.52–6.89] | 75.0% [0.0%–80.0%] | 66.7% [0.0%–75.0%] | 3/3 |
| skateboard | C | 50,763 [50,575–55,147] | 4,799 [4,611–9,123] | 4 [4–4] | 1 [1–14] | 12.80 [12.76–15.31] | 6.48 [6.45–6.94] | 69.2% [69.2%–90.0%] | 75.0% [75.0%–75.0%] | 3/3 |

Ratios divide B's median by C's median. Overlap refers to the observed
min–max ranges. The three repetitions provide no population-level estimate.

| Task | B/C total tokens | B/C above overhead | Fewer reads with C? | Median precision B → C | Median recall B → C |
|---|---:|---:|---|---|---|
| pizza | 1.42× overlap | 2.02× overlap | no | 100.0% → 100.0% | 78.9% → 73.7% |
| cat | 1.23× overlap | 1.13× overlap | no | 100.0% → 100.0% | 55.6% → 55.6% |
| skateboard | 0.97× overlap | 0.77× overlap | no | 75.0% → 69.2% | 66.7% → 75.0% |

**The Codex observations do not support the pre-registered hypothesis.**
All three total-token ranges overlap, so no difference is established.
The same holds after subtracting overhead. C never reduced median reads.
For pizza C had lower median recall. For cats C had the same precision and
recall and more median reads. For skateboards C had higher median recall
with lower median precision and slightly higher median tokens.

The agents received at least ten candidates on every album search, but the
request could not force inspection of every original. In seven of nine B
trials Codex made its own grid, including one montage of all 500 photos.
C opened the VisionGrep sheet in all nine trials and also opened originals
in three. All six cat trials returned precisely the ten matches above
threshold. The missing eight never appeared in those search results.

### Image context cost

Codex reports call-level usage without a separate image-token field.
For each batch of original photos or VisionGrep sheets without a shell command, I subtracted the preceding call's input
and output from the next call's input, summed these increments and divided
by the number of images. This includes tool formatting and any filename labels and excludes mixed
shell output, baseline montages and agent-made grids. These are approximate
increases in context per read, not billing rates.

- Original photos — 19,474 / 59 = **330.1** tokens per photo.
- VisionGrep sheets — 11,022 / 9 = **1,224.7** tokens per sheet.

### Claude Code

**Phase 2 stopped after the check.** On 28 December, Claude Code 2.1.307
used the Pro subscription login for one 500-photo pizza-album trial in C.
The final usage record reported **486,733 tokens**, exceeding the 300,000
check threshold by 186,733. This counts toward the 3M phase budget. None
of the 18 comparison trials started. The Sonnet hypothesis and the difference
between agents remain untested.

| Input | Cache creation | Cache read | Output | Total | Above overhead | Wall s | Index s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 92,226 | 390,300 | 4,185 | 486,733 | 332,062 | 46.96 | 7.86 |

Claude returned all 19 verified matches and one extra grilled flatbread
(`000000258883.jpg`), for **95% precision and 100% recall**. The transcript
contains 11 distinct assistant message IDs with 14,061 first-call input
tokens. Claude separately reported 34 turns. Its USD estimate was $0.449828,
which does not establish a subscription charge. The CLI warned that it
did not recognize the model name, but the assistant messages and final
model usage both reported `claude-sonnet-5-6`.

The 25 image reads comprised one VisionGrep sheet, 20 agent-made grids
covering all 500 photos and four originals. Input grew from 19,804 to
89,083 tokens after the 20 grids. It grew by 2,174 after the four originals
(543.5 per original including message overhead). The VisionGrep sheet shared
a response with shell output, so its individual token cost cannot be isolated.

Safe and restricted modes, strict MCP configuration, disabled slash commands,
disabled auto-memory and no session persistence were requested. The startup
record showed only Bash and Read, no MCP servers or skills, and three
built-in plugins (agents-md, telemetry and plugin-authoring). The sandbox
denied writes to Claude's scratch directory, including the first sheet
attempt. A sheet written inside the trial folder succeeded.

### Audit

Raw records in `~/.cache/visiongrep-bench/runs/` include environment checks,
commands, answers, usage per call and scoring. Each B/C trial indexed a fresh
folder. The `--trial-python` argument pointed to the local Pillow-enabled
interpreter for both invocations.

- `agent-tokens-20261228T063127591829Z` — 100 photos, A only, buses and pizza-album, three repetitions.
- `agent-tokens-20261228T063256391703Z` — 500 photos, B and C, pizza-album, cat-album and skateboard-album, three repetitions. The remaining budget was 11,590,173 tokens.
- `agent-tokens-20261228T064341478501Z` — Claude Code check only, pizza-album, 500 photos, C.

### Proposed README text

> In [repeated tests](benchmarks/results/agent-tokens-2026-12-27.md#repeated-runs-28-december-2026) on 500 photos, Codex CLI with GPT-6 Luna used VisionGrep to find 10 of 18 cat photos with no false positives in all six searches. The default score threshold excluded the other eight, so check lower-scoring candidates when completeness matters.
