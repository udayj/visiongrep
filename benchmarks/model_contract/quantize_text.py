#!/usr/bin/env python3
"""Dynamically quantize the dynamic-sequence DataComp CLIP text model from ``export_text.py``.

``--keep-fp32`` names weight prefixes whose MatMul and Gemm nodes stay in FP32. The vision model
keeps its first transformer block and final projection in FP32; the same choice is available
here as ``--keep-fp32 model.transformer.resblocks.0. model.text_projection``.
"""

# Reproduction environment: onnx==1.20.1, onnxruntime==1.27.0

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import tempfile
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_sources(graph: onnx.GraphProto) -> dict[str, set[str]]:
    """Maps each tensor to the initializers it is computed from without passing a graph input."""
    initializers = {initializer.name for initializer in graph.initializer}
    sources = {name: {name} for name in initializers}
    for node in graph.node:
        inputs = [name for name in node.input if name]
        if inputs and all(name in sources for name in inputs):
            found = set().union(*(sources[name] for name in inputs))
            for output in node.output:
                sources[output] = found
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--textual-onnx", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--keep-fp32", nargs="*", default=[], metavar="PREFIX")
    args = parser.parse_args()

    for package, expected in (("onnx", "1.20.1"), ("onnxruntime", "1.27.0")):
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise RuntimeError(f"{package} version must be {expected}, got {actual}")
    actual = sha256(args.textual_onnx)
    if actual != args.expected_sha256:
        raise ValueError(f"checksum mismatch for {args.textual_onnx}: got {actual}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        preprocessed = Path(directory) / "preprocessed.onnx"
        quant_pre_process(args.textual_onnx, preprocessed, skip_symbolic_shape=True)
        graph = onnx.load(preprocessed).graph
        sources = weight_sources(graph)
        nodes_to_exclude = set()
        candidates = 0
        for node in graph.node:
            if node.op_type not in ("MatMul", "Gemm") or len(node.input) < 2:
                continue
            weights = sources.get(node.input[1], set())
            if not weights:
                continue
            candidates += 1
            if any(weight.startswith(prefix) for weight in weights for prefix in args.keep_fp32):
                nodes_to_exclude.add(node.name)
                # ORT replaces Gemm with MatMul before applying exclusions.
                if node.op_type == "Gemm":
                    nodes_to_exclude.add(node.name + "_MatMul")
        excluded = {name for name in nodes_to_exclude if not name.endswith("_MatMul")}
        if args.keep_fp32 and not excluded:
            raise ValueError("--keep-fp32 matched no weight MatMul or Gemm node")
        quantize_dynamic(
            preprocessed,
            args.output,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=sorted(nodes_to_exclude),
            extra_options={"MatMulConstBOnly": True},
        )
    integer_nodes = sum(
        node.op_type in ("MatMulInteger", "DynamicQuantizeMatMul")
        for node in onnx.load(args.output).graph.node
    )
    print(
        f"{args.output}: {args.output.stat().st_size} bytes, sha256 {sha256(args.output)}, "
        f"{candidates} weight products, {len(excluded)} kept in FP32, {integer_nodes} integer nodes"
    )


if __name__ == "__main__":
    main()
