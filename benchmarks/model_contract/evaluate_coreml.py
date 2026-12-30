#!/usr/bin/env python3
"""Validate the batch-8 vision ML Program against the 500-image quality corpus."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "coremltools==9.0", "numpy==2.2.6", "onnxruntime==1.32.0",
#     "tokenizers==0.22.2", "pillow==13.0.0",
# ]
# ///

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
import numpy as np
from tokenizers import Tokenizer

import evaluate_int8 as common
import bench
import quality

OBJECTS = bench.CACHE / "objects"
BATCH = 8


def load_sample(unit, compiled, package=None):
    start = perf_counter()
    if package is not None:
        ct.models.utils.compile_model(str(package), str(compiled))
    model = ct.models.CompiledMLModel(str(compiled), compute_units=unit)
    elapsed_ms = (perf_counter() - start) * 1000
    del model
    return elapsed_ms


def speed(package, unit, inputs, directory):
    cold, cached = [], []
    for i in range(5):
        compiled = directory / f"trial-{i}.mlmodelc"
        # Each load gets a new interpreter. Exclude process startup and imports.
        for source, samples in ((package, cold), (None, cached)):
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
                samples.append(worker.submit(load_sample, unit, compiled, source).result())

    model = ct.models.CompiledMLModel(str(compiled), compute_units=unit)
    for _ in range(3):
        model.predict(inputs)
    times = []
    for _ in range(60):
        start = perf_counter()
        model.predict(inputs)
        times.append((perf_counter() - start) * 1000)
    print(unit.name, json.dumps({
        "median_cold_ms": median(cold),
        "median_cached_ms": median(cached),
        "median_ms": median(times),
        "p95_ms": float(np.percentile(times, 95, method="inverted_cdf")),
        "images_per_second": BATCH * 1000 / median(times),
    }), flush=True)
    if unit == ct.ComputeUnit.ALL:
        placement(compiled)


def operations(block):
    for op in block.operations:
        yield op
        for child in op.blocks:
            yield from operations(child)


def placement(compiled):
    plan = MLComputePlan.load_from_path(str(compiled), compute_units=ct.ComputeUnit.ALL)
    counts = Counter()
    cpu = Counter()
    unknown = Counter()
    for function in plan.model_structure.program.functions.values():
        for op in operations(function.block):
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                unknown[op.operator_name] += 1
                continue
            device = type(usage.preferred_compute_device).__name__
            counts[device] += 1
            if device == "MLCPUComputeDevice":
                cpu[op.operator_name] += 1
    print("Placement", counts, "CPU", cpu, "Unassigned", unknown, flush=True)


def coreml_embeddings(package, images):
    model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.ALL)
    outputs = []
    for start in range(0, len(images), BATCH):
        rows = images[start:start + BATCH]
        pixels = np.zeros((BATCH, *rows[0].shape), dtype=np.float32)
        pixels[:len(rows)] = rows
        values = model.predict({"pixels": pixels})["embedding"]
        if values.shape != (BATCH, 512) or values.dtype != np.float32:
            raise ValueError(f"Unexpected output: {values.shape}, {values.dtype}")
        outputs.append(values[:len(rows)])
    return common.normalize(np.concatenate(outputs))


def accuracy(package, paths, images, models):
    queries = bench.read(bench.HERE / "corpora/quality-500.json")["queries"]
    tokenizer = Tokenizer.from_file(str(models["datacomp_tokenizer.json"]))
    tokenizer.enable_truncation(max_length=77)
    tokenizer.no_padding()
    tokens = [np.asarray([row.ids], dtype=np.int64)
              for row in tokenizer.encode_batch([q["query"] for q in queries])]
    text = common.text_embeddings(common.create_session(models["datacomp_text_dynamic.onnx"]), tokens)
    fp32 = common.image_embeddings(common.create_session(models["datacomp_vision.onnx"]), images)
    int8 = common.image_embeddings(common.create_session(models["datacomp_vision_int8.onnx"]), images)
    coreml = coreml_embeddings(package, images)
    reference = common.retrieval_runs(queries, paths, fp32, text)
    for name, vectors in (("FP32", fp32), ("INT8", int8), ("CoreML", coreml)):
        runs = reference if name == "FP32" else common.retrieval_runs(queries, paths, vectors, text)
        if not all(np.isfinite(item["score"]) for row in runs for item in row["results"]):
            raise ValueError(f"Non-finite retrieval score for {name}")
        metrics = quality.evaluate(runs, 0.25)
        cosine = np.sum(fp32 * vectors, axis=1)
        differences = []
        for baseline, candidate in zip(reference, runs, strict=True):
            scores = {item["path"]: item["score"] for item in candidate["results"]}
            relevant = set(baseline["relevant"])
            differences.extend(item["score"] - scores[item["path"]]
                               for item in baseline["results"] if item["path"] in relevant)
        print(name, json.dumps({
            "max_abs": float(np.max(np.abs(fp32 - vectors))),
            "min_cos": float(cosine.min()), "mean_cos": float(cosine.mean(dtype=np.float64)),
            "recall": [metrics[f"recall_at_{k}"] for k in (1, 5, 10)],
            "top10": quality.top10_agreement(reference, runs),
            "pairs": len(differences), "mean": float(np.mean(differences)),
            "std": float(np.std(differences)),
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    package = parser.parse_args().package.resolve(strict=True)
    models = {}
    for row in bench.read(bench.HERE / "artifacts.json"):
        if row["name"] != "datacomp_text.onnx":
            path = OBJECTS / row["sha256"]
            common.verify(path, row["sha256"])
            models[row["name"]] = path
    paths, images = common.quality_images(OBJECTS)
    if len(paths) != 500:
        raise ValueError("Expected the 500-image benchmark corpus")
    inputs = {"pixels": np.ascontiguousarray(np.stack(images[:BATCH]))}
    for unit in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_AND_GPU,
                 ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY):
        with TemporaryDirectory() as directory:
            speed(package, unit, inputs, Path(directory))
    accuracy(package, paths, images, models)


if __name__ == "__main__":
    main()
