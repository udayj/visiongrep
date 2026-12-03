#!/usr/bin/env python3
"""Export the pinned DataComp CLIP text tower with a dynamic sequence length.

The exported graph accepts ``input: int64[batch, sequence]`` for any sequence length up to 77.
Positional embeddings and the causal mask are sliced to the input length, and pooling still
selects the highest token ID (the end-of-text token). Because the mask is causal, tokens up to
the end-of-text token never attend to padding, so trimming the input just past that token leaves
the embedding unchanged apart from floating-point noise.

The script verifies the export against the OpenCLIP reference, the pinned 77-token rclip ONNX
model, and the checked-in golden vectors at the full and trimmed lengths before writing it.
"""

# Reproduction environment: torch==2.10.0, open_clip_torch==3.3.0, onnx==1.20.1,
# onnxruntime==1.27.0, numpy==2.1.3, tokenizers==0.23.3

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import open_clip
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/fixtures/datacomp_golden.json"
MODEL_NAME = "ViT-B-32-256"
OPENCLIP_WEIGHTS_SHA256 = "92c26d60d3200ed5ed040dff31a8d19f8140648da8007216c25744c478deef27"
TEXTUAL_ONNX_SHA256 = "ee267cd64f0f77362670ae0140476ed51ee8c5a761d41636e09997f2fdddcacc"
TOKENIZER_SHA256 = "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85"
CONTEXT_LENGTH = 77
EOT_TOKEN_ID = 49407
COSINE_TOLERANCE = 0.99999
MAX_ABSOLUTE_TOLERANCE = 1e-4
VERSIONS = {
    "torch": "2.10.0",
    "open_clip_torch": "3.3.0",
    "onnx": "1.20.1",
    "onnxruntime": "1.27.0",
    "numpy": "2.1.3",
    "tokenizers": "0.23.3",
}
EXTRA_QUERIES = (
    "",
    "cat",
    "a photo of a dog",
    "a person riding a bicycle down a busy city street at night in the rain",
    "receipt",
    # Longer than the context: exercises truncation, which must keep end-of-text as the last token.
    " ".join(["a very long caption about a crowded harbour full of colourful boats"] * 8),
)


class DynamicTextEncoder(torch.nn.Module):
    """OpenCLIP ``encode_text`` with positions and the causal mask sliced to the input length."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        model = self.model
        length = tokens.shape[1]
        x = model.token_embedding(tokens)
        x = x + model.positional_embedding[:length]
        x = model.transformer(x, attn_mask=model.attn_mask[:length, :length])
        x = model.ln_final(x)
        x = x[torch.arange(x.shape[0]), tokens.argmax(dim=-1)]
        return x @ model.text_projection


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch for {path}: expected {expected}, got {actual}")


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = normalize(reference)
    candidate = normalize(candidate)
    return {
        "minimum_cosine": float(np.sum(reference * candidate, axis=-1).min()),
        "maximum_absolute_error": float(np.abs(reference - candidate).max()),
    }


def require_close(label: str, metrics: dict[str, float]) -> None:
    if (metrics["minimum_cosine"] < COSINE_TOLERANCE
            or metrics["maximum_absolute_error"] > MAX_ABSOLUTE_TOLERANCE):
        raise ValueError(f"{label} is outside the parity tolerance: {metrics}")


def end_of_text_length(tokens: np.ndarray) -> int:
    """Returns the length that keeps every row's end-of-text token."""
    return int(tokens.argmax(axis=-1).max()) + 1


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run(model: ort.InferenceSession, tokens: np.ndarray) -> np.ndarray:
    return model.run(None, {model.get_inputs()[0].name: tokens})[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip-weights", required=True, type=Path)
    parser.add_argument("--textual-onnx", required=True, type=Path, help="pinned 77-token rclip model")
    parser.add_argument("--tokenizer", required=True, type=Path, help="pinned tokenizer.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    for package, expected in VERSIONS.items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise RuntimeError(f"{package} version must be {expected}, got {actual}")
    require_sha256(args.openclip_weights, OPENCLIP_WEIGHTS_SHA256)
    require_sha256(args.textual_onnx, TEXTUAL_ONNX_SHA256)
    require_sha256(args.tokenizer, TOKENIZER_SHA256)

    torch.manual_seed(0)
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=str(args.openclip_weights))
    model.eval()
    if model.text_pool_type != "argmax" or model.context_length != CONTEXT_LENGTH:
        raise ValueError("OpenCLIP text tower no longer matches the exported pooling contract")
    encoder = DynamicTextEncoder(model).eval()

    golden = json.loads(GOLDEN.read_text())
    queries = [case["query"] for case in golden["queries"]] + list(EXTRA_QUERIES)
    reference_tokens = open_clip.get_tokenizer(MODEL_NAME)(queries).numpy().astype(np.int64)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=CONTEXT_LENGTH)
    tokenizer.enable_padding(length=CONTEXT_LENGTH, pad_id=0, pad_token="<|endoftext|>")
    tokens = np.asarray([row.ids for row in tokenizer.encode_batch(queries)], dtype=np.int64)
    if not np.array_equal(tokens, reference_tokens):
        raise ValueError("pinned tokenizer.json does not reproduce OpenCLIP token IDs")
    for case, row in zip(golden["queries"], tokens):
        if row.tolist() != case["token_ids"]:
            raise ValueError(f"token IDs differ from the golden fixture for {case['query']!r}")
    if tokens[-1, -1] != EOT_TOKEN_ID:
        raise ValueError("truncated query does not end with the end-of-text token")

    with torch.no_grad():
        reference = model.encode_text(torch.from_numpy(tokens)).numpy()
        sliced = encoder(torch.from_numpy(tokens)).numpy()
    require_close("sliced PyTorch encoder", compare(reference, sliced))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        exported = Path(directory) / "textual-dynamic.onnx"
        torch.onnx.export(
            encoder,
            (torch.from_numpy(tokens[:2, :8]),),
            str(exported),
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes=({0: torch.export.Dim("batch"), 1: torch.export.Dim("sequence", max=CONTEXT_LENGTH)},),
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
        graph = onnx.load(exported)
        onnx.checker.check_model(graph, full_check=True)
        dimensions = graph.graph.input[0].type.tensor_type.shape.dim
        if [dimension.dim_param for dimension in dimensions] != ["batch", "sequence"]:
            raise ValueError("exported text model does not declare a dynamic sequence dimension")
        onnx.save(graph, args.output)

    candidate = session(args.output)
    pinned = session(args.textual_onnx)
    pinned_full = run(pinned, tokens)
    report = {"queries": queries[:-1] + ["<long query, truncated>"]}
    checks = {
        "openclip_vs_pinned_onnx_77": compare(reference, pinned_full),
        "candidate_77_vs_openclip": compare(reference, run(candidate, tokens)),
        "candidate_77_vs_pinned_onnx_77": compare(pinned_full, run(candidate, tokens)),
    }
    trimmed = np.concatenate(
        [run(candidate, row[None, :end_of_text_length(row[None, :])]) for row in tokens]
    )
    checks["candidate_trimmed_vs_openclip"] = compare(reference, trimmed)
    checks["candidate_trimmed_vs_pinned_onnx_77"] = compare(pinned_full, trimmed)
    batch = tokens[:, :end_of_text_length(tokens)]
    checks["candidate_batch_trimmed_to_longest_vs_openclip"] = compare(reference, run(candidate, batch))
    golden_vectors = np.stack([
        np.frombuffer(bytes.fromhex(case["embedding_le_hex"]), dtype="<f4")
        for case in golden["queries"]
    ])
    checks["candidate_trimmed_vs_golden"] = compare(golden_vectors, trimmed[:len(golden_vectors)])
    for label, metrics in checks.items():
        require_close(label, metrics)
    report["trimmed_lengths"] = [end_of_text_length(row[None, :]) for row in tokens]
    report["checks"] = checks
    report["output"] = {"path": str(args.output), "bytes": args.output.stat().st_size,
                        "sha256": sha256(args.output)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
