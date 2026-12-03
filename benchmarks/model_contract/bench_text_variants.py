#!/usr/bin/env python3
"""Compare text encoder variants end to end with one VisionGrep binary.

Each variant gets its own cache directory, so its own shared server, index and optimized-graph
cache. ``pinned`` uses the downloaded model; any other variant loads a local model through
``VISIONGREP_DEV_TEXT_MODEL``. Images come from ``bench.py prepare``.

Reported per variant and query set:
- warm server: ``--timing`` reports for novel queries, which must say ``shared_server``,
- one-shot: ``--no-server`` wall time and peak RSS for a novel query with a warm index and
  optimized-graph cache,
- the model file size.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))
import bench  # noqa: E402

PINNED_MODELS = Path.home() / ".cache/visiongrep/models"
MODEL_FILES = ("datacomp_vision_int8.onnx", "datacomp_text.onnx", "datacomp_tokenizer.json")
QUERIES = {
    "short": [
        "a dog", "red car", "sunset beach", "a cat", "pizza", "snowy mountain", "two horses",
        "a clock", "kitchen", "surfer", "a train", "a giraffe", "bicycle", "a laptop",
    ],
    "medium": [
        "a man riding a bicycle down a busy city street",
        "two dogs playing with a frisbee in a green park",
        "a plate of pasta with tomatoes and basil on a wooden table",
        "a red double decker bus parked next to a brick building",
        "a young woman holding an umbrella in the rain at night",
        "a group of people skiing down a snowy mountain slope",
        "an orange cat sleeping on a laptop keyboard near a window",
        "a small boat floating on a calm lake surrounded by trees",
        "a child flying a colorful kite on a windy beach",
        "a herd of zebras drinking water at a muddy river bank",
        "a kitchen with white cabinets and a stainless steel fridge",
        "a baseball player swinging a bat during a night game",
        "a tall clock tower in the middle of a town square",
        "an airplane taking off from a runway on a cloudy day",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--variant", nargs=2, action="append", required=True, metavar=("NAME", "MODEL"),
                        help="MODEL is 'pinned' or a local ONNX text model")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--one-shot-samples", type=int, default=7)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def stage(root, binary, model):
    models = root / "cache/visiongrep/models"
    models.mkdir(parents=True)
    for name in MODEL_FILES:
        (models / name).symlink_to(PINNED_MODELS / name)
        # Verified manifests key on size and mtime, which a symlink shares with its target.
        shutil.copyfile(PINNED_MODELS / f"{name}.verified.json", models / f"{name}.verified.json")
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(root / "cache")
    env.pop("VISIONGREP_DEV_TEXT_MODEL", None)
    if model != "pinned":
        env["VISIONGREP_DEV_TEXT_MODEL"] = str(Path(model).resolve())
    size = (PINNED_MODELS / "datacomp_text.onnx" if model == "pinned" else Path(model)).stat().st_size
    return {"binary": binary, "env": env, "root": root, "text_model_bytes": size}


def search(variant, images, query, *extra):
    command = [str(variant["binary"]), query, str(images), "--json", "--quiet", "--top", "5",
               "--index-path", str(variant["root"] / "index.db"), *extra]
    started = time.perf_counter()
    child = subprocess.Popen(command, env=variant["env"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, usage = os.wait4(child.pid, 0)
    elapsed = time.perf_counter() - started
    code = os.waitstatus_to_exitcode(status)
    if code not in (0, 1):
        raise RuntimeError(f"{command} failed: {child.stderr.read().decode(errors='replace')[-2000:]}")
    child.stderr.close()
    return elapsed * 1000, bench.rss_bytes(usage.ru_maxrss, sys.platform)


def timed_search(variant, images, query):
    report_path = variant["root"] / "timing.json"
    search(variant, images, query, "--timing", "--timing-file", str(report_path))
    report = json.loads(report_path.read_text())
    mode = report["environment"]["execution"]["mode"]
    if mode != "shared_server":
        raise RuntimeError(f"search ran {mode}, not on the shared server")
    phases = {row["phase"]: row["elapsed_ms"] for row in report["phases"]}
    return {"text_inference_ms": phases["text_inference"], "total_wall_ms": report["total_wall_ms"]}


def stop_servers(variants):
    for variant in variants:
        subprocess.run([str(variant["binary"]), "server", "stop"], env=variant["env"], capture_output=True, check=True)


def server_rss_bytes(variant):
    output = subprocess.check_output(["ps", "-axo", "pid=,rss=,command="], text=True)
    binary = str(variant["binary"])
    candidates = [line.split(None, 2) for line in output.splitlines() if binary in line and "server" in line]
    return [int(rss) * 1024 for _, rss, _ in candidates]


def median(values):
    return statistics.median(values) if values else None


def main():
    args = parse_args()
    rows = bench.inputs()
    bench.verify(rows)
    report = {"binary": str(args.binary), "samples": args.samples, "variants": {}}
    with tempfile.TemporaryDirectory(prefix="vg-", dir="/tmp") as directory:
        # The shared server socket lives under XDG_CACHE_HOME, whose path must stay short.
        root = Path(directory)
        images = root / "images"
        images.mkdir()
        for row in rows:
            shutil.copyfile(bench.CACHE / "objects" / row["sha256"], images / row["file_name"])
        variants = {name: stage(root / name, args.binary, model) for name, model in args.variant}
        try:
            for name, variant in variants.items():
                print(f"{name}: indexing and warming the server", file=sys.stderr, flush=True)
                search(variant, images, "warmup query one")
                timed_search(variant, images, "warmup query two")
                report["variants"][name] = {"text_model_bytes": variant["text_model_bytes"], "server": {}}
            for label, queries in QUERIES.items():
                samples = {name: [] for name in variants}
                for n in range(args.samples):
                    query = queries[n % len(queries)] + ("" if n < len(queries) else f" {n}")
                    order = list(variants) if n % 2 == 0 else list(reversed(variants))
                    for name in order:
                        samples[name].append(timed_search(variants[name], images, query) | {"query": query})
                for name, rows_ in samples.items():
                    report["variants"][name]["server"][label] = {
                        "median_text_inference_ms": median([r["text_inference_ms"] for r in rows_]),
                        "median_total_wall_ms": median([r["total_wall_ms"] for r in rows_]),
                        "samples": rows_,
                    }
            stop_servers(variants.values())
            for name, variant in variants.items():
                # Measure one server at a time: every variant's server runs the same binary.
                search(variant, images, "rss warmup")
                for query in QUERIES["medium"][:3]:
                    timed_search(variant, images, query + " rss")
                report["variants"][name]["server_rss_bytes"] = server_rss_bytes(variant)
                stop_servers([variant])
            for name, variant in variants.items():
                print(f"{name}: one-shot searches", file=sys.stderr, flush=True)
                one_shot = [search(variant, images, f"one shot query {n}", "--no-server")
                            for n in range(args.one_shot_samples)]
                report["variants"][name]["one_shot"] = {
                    "median_wall_ms": median([ms for ms, _ in one_shot]),
                    "median_peak_rss_bytes": median([rss for _, rss in one_shot]),
                    "samples": [{"wall_ms": ms, "peak_rss_bytes": rss} for ms, rss in one_shot],
                }
        finally:
            stop_servers(variants.values())

    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(f"{'variant':16} {'set':7} {'text_inference ms':>18} {'total ms':>9}")
    for name, row in report["variants"].items():
        for label, values in row["server"].items():
            print(f"{name:16} {label:7} {values['median_text_inference_ms']:18.2f} {values['median_total_wall_ms']:9.2f}")
    print(f"\n{'variant':16} {'one-shot ms':>12} {'one-shot RSS MiB':>17} {'server RSS MiB':>15} {'model MiB':>10}")
    for name, row in report["variants"].items():
        server = row["server_rss_bytes"]
        print(f"{name:16} {row['one_shot']['median_wall_ms']:12.1f} "
              f"{row['one_shot']['median_peak_rss_bytes'] / 1048576:17.1f} "
              f"{(server[0] / 1048576 if len(server) == 1 else float('nan')):15.1f} "
              f"{row['text_model_bytes'] / 1048576:10.1f}")


if __name__ == "__main__":
    main()
