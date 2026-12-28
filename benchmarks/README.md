# Benchmarks

The comparison tool builds two commits and measures them alternately on the same
machine. It reports timing and peak memory, checks that search results agree, and
can compare retrieval quality. Each comparison is fresh; results from separate
runs are not intended to be combined.

## Local comparisons

Python 3.12, Git, Rust and Cargo are required. Download and verify the pinned
models and images once, then compare committed revisions:

```sh
python3 benchmarks/bench.py prepare
python3 benchmarks/bench.py compare v0.2.0 HEAD --samples 15
python3 benchmarks/bench.py quality v0.2.0 HEAD
```

The default
comparison runs every scenario except the slower index build; use
`--scenarios all` to include it or pass comma-separated scenario names. Use
`--allow-output-changes` when a model or preprocessing change intentionally
changes search results. Raw samples and machine information are saved under
`~/.cache/visiongrep-bench/runs/`.

The table reports medians and the percentage change in elapsed time; positive
values mean the candidate is faster. The paired bootstrap interval is an
approximate 95% interval. Run `compare HEAD HEAD` to see the noise on your
machine, and close other heavy applications while measuring. Quality reports
retrieval metrics and, for two revisions, their differences and the fraction of
queries with identical top-ten results.

`python3 benchmarks/bench.py calibration REF` compares the fixed 0.25 cutoff
with raw thresholds, robust z-scores and their combination, tuned separately
for text and image queries at 5%, 10% and 25% false match budgets.
The 500 photos include no screenshots. Simulated folders stop at 200 images,
so they cannot show how high chance matches score at 100,000 images. Absences
rely on COCO labels without exhaustive manual checks, and image queries use
shared categories as an approximation of relevance.

`python3 benchmarks/bench.py fusion REF` compares combined text and image
rankings against single terms and, for text pairs, a single phrased query.
All eligible pairs enter the 70/30 split without a cap. Only `and` pairs are
unordered. Negation requires B in at least a third of A images after excluding
any reference image. Paired counts show test-task wins, losses and ties on
hit@10 against raw-sum for z-sum and, where applicable, the phrased query.
The 500 photos include no screenshots. Relevance uses COCO labels without
exhaustive manual checks. Each phrase uses one template and better wording
could score higher. Only the chosen category of a reference image counts
for relevance, even when the scene contains other objects.

`python3 benchmarks/bench.py multi-image REF` caches one image search per
COCO photo, then compares mean and maximum scores for same-subject and
mixed references. Each eligible category gets ten seeded draws per reference
count. The single baseline averages individual rankings with all references
excluded. Mixed pairs use the first files by name. Mixed
`both@10` counts both labels even on one photo.
For `unlike`, the first B photo must lack A and at least a third of remaining
A photos must contain B. Only the subtraction weight is tuned on the 70%
training split, by hit@10. Same and mixed use all tasks. Pooled acceptance
at 0.60 compares single, raw mean, normalized mean and max. COCO labels
approximate relevance.

## Agent photo searches

Use Python 3.12+, the local build requirements above and a signed-in Codex
CLI. The default backend is `--agent codex --model gpt-6-luna` with low
reasoning. The scripted run used `~/.local/bin/codex` 0.179.0 from PATH.
Check `codex --version` and `codex login status` first. The runner reports
the login method before starting. Trials send prompts, tool output and
potentially photos to the provider.

```sh
python3 benchmarks/bench.py prepare
python3 benchmarks/bench.py agent-tokens --dry-run
python3 benchmarks/bench.py agent-tokens --conditions C --tasks pizza --sizes 500
python3 benchmarks/bench.py agent-tokens --tasks buses pizza tennis skiing cats hydrant elephant zebras penguins --sizes 100 500 --a-tasks buses pizza --dry-run
python3 benchmarks/bench.py agent-tokens --tasks buses pizza tennis skiing cats hydrant elephant zebras penguins --sizes 100 500 --a-tasks buses pizza --token-limit 6952319
```

The third command runs a single check. The last runs 38 trials and uses
the remaining allowance after the 47,681-token check. Each invocation
starts its own counter. The runner stops after any run exceeding 2M tokens
or when the cumulative count exceeds `--token-limit` (default 7M). This
cannot cap an in-flight request. A timeout (`--timeout`, default 600 seconds
per agent process) kills the process group. Execution errors or timeouts stop
the plan. A completed Codex turn with a non-JSON answer counts toward usage
and is marked invalid without a correctness score.
Use `--dry-run` for plans without builds, indexing or agent calls.

Choose space-separated `--tasks`, `--conditions` and `--sizes`. Defaults are
buses, A B C, 100 photos and one repetition. A skips 500. Use
`--repetitions`, `--a-tasks` and `--a-repetitions` for larger plans.
The earlier desktop pilot used six tasks. Its [record](results/agent-tokens-2026-12-27.md)
is separate from the scripted CLI measurements.

### Conditions and tasks

Each trial starts outside the repository with only a fresh copy of
`photos/` in its working directory. A uses a system PATH without VisionGrep.
B adds a build of HEAD and instructions for JSON search and verification.
C adds numbered sheet instructions. B can still discover the sheet option.
The agent chooses its own queries, cutoffs and verification strategy.
B and C each get a fresh cache with pinned models and a timed
`visiongrep index photos --no-server` before the agent starts. Wall time
covers the agent process and excludes staging and indexing.

The six original tasks cover double-decker buses, cats beside open laptops,
a flowing hydrant, a red blanket on an elephant, a tight rear view of a
zebra pair and an absence (penguins). All 500 photos were reviewed as
thumbnails, with larger views for matches and near misses. The 100-photo
folder keeps the original ten positive photos and 90 others drawn with
seed 16. All three new answers already occur in that draw.

For each new task I visually checked every candidate returned on 500 photos
by `visiongrep "<subject>" photos --json --top 36 --threshold 0.25 --contact-sheet sheet.png`
and inspected the matching original. Each has one answer. These counts
describe the plain subject query. A detailed query can return far fewer.

| Subject | Passing photos | Detail | COCO image ID |
|---|---:|---|---:|
| pizza | 16 | Slice on a black plate, dashed placemat | 173004 |
| tennis | 15 | White visor, low two-handed shot on grass | 179487 |
| skiing | 14 | Airborne, yellow pants, green jacket with dark sleeves | 164885 |

### Measurement and limitations

Codex reads the pilot note and task from stdin, with workspace-write
sandboxing, login shells disabled, user config ignored and subagents disabled.
The trial cache is an additional writable directory for B/C. The host's
`~/.codex/AGENTS.md` was empty. Built-in instructions, system tools, managed
policy and authentication remain. Workspace-write restricts writes but
does not isolate all reads. Hiding VisionGrep from PATH also limits other
non-system utilities. The baseline may try to make a montage or give up.

The CLI's JSON stream supplies aggregate input (including cached input),
output, tool events and final text, cross-checked against
`--output-last-message`. The matching thread under `~/.codex/sessions`
supplies the served model and individual call usage. A missing final usage
record or a discrepancy with the call totals stops the run. Count each
completed `view_image` event, including sheets. VisionGrep counts use direct
shell invocations and can miss scripts or loops. Codex gives no USD cost.
Tokens above overhead equal total tokens minus the number of model calls
times the first call's input, including cached input. This estimates repeated
prompt cost. The first input also contains the task and tool note.

`--agent claude` selects Claude Code (default `claude-sonnet-5-6`, 40 turns,
$3 budget). It uses `ANTHROPIC_API_KEY` if set or a Claude subscription login,
safe and restricted modes, Read and sandboxed Bash, and an appended system
note. Claude reports input and cache tokens separately. Its cost estimate
can differ from subscription charges.

Results append to `results/agent-tokens-<UTC date>.md`. Raw streams, stderr,
Codex final messages and scored JSON records live under
`~/.cache/visiongrep-bench/runs/agent-tokens-<timestamp>/`. Keep them private.
Scoring uses unique paths on the final line, which must be JSON. Empty picks score zero on
positive tasks. Only an explicit empty list succeeds on penguins. Completion
means a valid response, irrespective of correctness. Single observations can
vary with strategy and candidate count. The report divides summed median
token counts on matching tasks and folder sizes. It gives the valid answer
count and averages precision and recall over scored positive trials. Absence
accuracy is separate. Overall token counts include invalid answers.

## AWS

Copy `aws-settings.example.json` outside the repository and fill in the existing
account resources. Install and configure the AWS CLI, then run:

```sh
python3 benchmarks/bench.py aws-run v0.2.0 HEAD --settings /path/to/settings.json
python3 benchmarks/bench.py aws-fetch RUN_ID --settings /path/to/settings.json
python3 benchmarks/bench.py aws-list --settings /path/to/settings.json
```

`aws-run --dry-run` prints the user data and AWS commands without launching an
instance. Both commits must be reachable from a remote-tracking branch or tag so
the worker can clone them. Each run uses its own instance and S3 prefix. The
default `c7a.xlarge` has four dedicated vCPUs and 8 GiB RAM, the minimum for
reliable measurements: builds use about 2–4 GiB, a search process about
400–650 MiB, and two servers about 1–1.3 GiB. Models and optimized graphs
benefit from page cache. Burstable instances are refused because exhausted CPU
credits skew timings. The encrypted 40 GiB gp3 volume leaves room for builds,
caches and corpus copies.

The instance shuts down after the run or the `--max-minutes` deadline (60 by
default). An independent AWS Scheduler deadline terminates it ten minutes
later even if the instance hangs; the schedule deletes itself after firing.
`aws-list` shows active instances and pending schedules, and should show
nothing after runs and deadlines finish. To terminate a stray instance:

```sh
aws ec2 terminate-instances --instance-ids INSTANCE_ID --region REGION
```

The operator needs EC2 run, describe and terminate permissions; `iam:PassRole`
for the worker profile and Scheduler role; Scheduler create and list; and S3
read access to the bucket's `runs/` prefix.

## Text encoder

VisionGrep's text model is an FP32 dynamic-sequence export of the OpenCLIP text tower.
`model_contract/export_text.py` exports the tower with a dynamic sequence length
and checks it against OpenCLIP, the FP32 77-token rclip ONNX model and the golden vectors.
`model_contract/quantize_text.py` quantizes the export, and `model_contract/evaluate_text.py`
compares COCO val2017 text-to-image recall of text models against the shipped INT8 vision model.
Dynamic INT8 quantization of the text tower is not shipped. ONNX Runtime 1.24 is accurate on it
only on CPUs where it uses KleidiAI's per-row activation quantization, such as the Apple M4. On
x86 and M1-M3 its embeddings fell to cosine 0.55 against FP32, and keeping block 0 in FP32 fixed
the accuracy but was slower than FP32 for short queries.
These scripts need the pinned versions listed at the top of each file in an isolated virtual
environment.

`model_contract/bench_text_variants.py` compares the text query path of two or more binaries,
each with its own pinned text model: warm-server `text_inference` and total time from `--timing`,
one-shot time and peak memory, and shared-server memory. Run `bench.py prepare` first. To try a
text model that is not pinned yet, build a binary whose `TEXT_MODEL` manifest entry names it and
add the file to `artifacts.json`.

```sh
python3 benchmarks/model_contract/bench_text_variants.py \
    --variant before /path/to/old/visiongrep --variant after target/release/visiongrep
```
