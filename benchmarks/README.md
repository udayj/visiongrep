# Benchmarks

The comparison tool builds two commits and measures them alternately on the same
machine. It reports timing and peak memory, checks that search results agree, and
can compare retrieval quality. Each comparison is fresh; results from separate
runs are not intended to be combined.

`bench.py` checks each binary's `--help` once before timing searches. It uses `--dir DIR`
for current builds and a positional directory for older releases.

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

## Native Core ML vision encoder

On macOS, run `python3 benchmarks/bench.py prepare` for the 500 images, ONNX
references and tokenizer. Download
[`open_clip_model.safetensors`](https://huggingface.co/laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K/resolve/4afec35ffe57a943d569ff7ee888061830164da8/open_clip_model.safetensors)
to the directory below. Both scripts pin their Python dependencies for `uv`.

```sh
root="$HOME/.cache/visiongrep-bench/coreml-native"
uv run benchmarks/model_contract/convert_coreml.py \
    --openclip-weights "$root/open_clip_model.safetensors" --output-dir "$root/release"
uv run benchmarks/model_contract/evaluate_coreml.py \
    "$root/release/datacomp_vision_fp16.mlpackage"
```

Conversion verifies the weights, writes a new batch-8 FP16 ML Program for macOS 12
and prints file sizes and SHA-256 hashes. Keep the exact package you evaluate because
manifest UUIDs and the conversion date affect the hashes. Evaluation needs macOS 14.4 or later
for the compute plan. It compares Core ML and INT8 against FP32 and measures
compile, cached load and prediction times for each compute unit setting.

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
each supporting `--dir` and using its own pinned text model: warm-server `text_inference` and total time from `--timing`,
one-shot time and peak memory, and shared-server memory. Run `bench.py prepare` first. To try a
text model that is not pinned yet, build a binary whose `TEXT_MODEL` manifest entry names it and
add the file to `artifacts.json`.

```sh
python3 benchmarks/model_contract/bench_text_variants.py \
    --variant before /path/to/baseline/visiongrep --variant after target/release/visiongrep
```
