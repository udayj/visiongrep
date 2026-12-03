#!/usr/bin/env python3
"""Compare text encoder variants on COCO val2017 text-to-image retrieval.

Every variant is scored against the same image embeddings from the shipped INT8 vision model.
The FP32 77-token rclip model receives padded input. Every ``--candidate`` receives one caption at a
time, trimmed just past its end-of-text token, exactly as VisionGrep runs a query: dynamic INT8
activation scales depend on the whole input tensor, so batched or padded input would not be
representative of production.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_int8 as common  # noqa: E402

VISION_INT8_SHA256 = "f6ae78a288ea20d48c0c6190200aa62dff66f5ccc4c7c2bb7f2d7999b4236ffe"
TEXTUAL_ONNX_SHA256 = "ee267cd64f0f77362670ae0140476ed51ee8c5a761d41636e09997f2fdddcacc"
TOKENIZER_SHA256 = "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85"
KS = (1, 5, 10)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True, help="directory containing val2017/ and annotations/")
    parser.add_argument("--visual-int8", type=Path, required=True)
    parser.add_argument("--textual-fp32", type=Path, required=True, help="FP32 77-token rclip model")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--candidate", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--image-cache", type=Path, help="reuse or save INT8 image embeddings (.npy)")
    return parser.parse_args()


def recalls(text, images, correct):
    hits = np.zeros(len(KS), dtype=np.int64)
    for start in range(0, len(text), 256):
        scores = text[start:start + 256] @ images.T
        # Images are ordered by filename, so stable sorting resolves ties consistently.
        top = np.argsort(-scores, axis=1, kind="stable")[:, :max(KS)]
        targets = correct[start:start + 256, None]
        for column, k in enumerate(KS):
            hits[column] += np.count_nonzero(np.any(top[:, :k] == targets, axis=1))
    return hits / len(text)


def trimmed_embeddings(session, tokens):
    rows = []
    started = time.perf_counter()
    for index, row in enumerate(tokens):
        length = int(row.argmax()) + 1
        rows.append(common.infer(session, row[None, :length])[0])
        if (index + 1) % 2000 == 0:
            print(f"\r  {index + 1}/{len(tokens)}", end="", file=sys.stderr, flush=True)
    print(f"\r  {len(tokens)} captions in {time.perf_counter() - started:.1f} s", file=sys.stderr)
    return common.normalize(np.stack(rows))


def main():
    args = parse_args()
    common.verify(args.visual_int8, VISION_INT8_SHA256)
    common.verify(args.textual_fp32, TEXTUAL_ONNX_SHA256)
    common.verify(args.tokenizer, TOKENIZER_SHA256)
    paths, captions, correct = common.coco_corpus(args.coco)

    if args.image_cache is not None and args.image_cache.is_file():
        images = np.load(args.image_cache)
    else:
        print("Embedding COCO images with the INT8 vision model...", file=sys.stderr, flush=True)
        images = common.coco_image_embeddings(common.create_session(args.visual_int8), paths)
        if args.image_cache is not None:
            np.save(args.image_cache, images)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77, pad_id=0, pad_token="<|endoftext|>")
    tokens = np.asarray([row.ids for row in tokenizer.encode_batch(captions)], dtype=np.int64)
    lengths = tokens.argmax(axis=1) + 1

    print("Embedding captions with the FP32 77-token model...", file=sys.stderr, flush=True)
    baseline = common.coco_text_embeddings(common.create_session(args.textual_fp32), tokens)
    variants = {"fp32-77": baseline}
    for name, path in args.candidate:
        print(f"Embedding captions with {name}...", file=sys.stderr, flush=True)
        variants[name] = trimmed_embeddings(common.create_session(path), tokens)

    report = {
        "images": len(paths),
        "captions": len(captions),
        "trimmed_length": {
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
        },
        "variants": {},
    }
    reference = recalls(baseline, images, correct)
    for name, vectors in variants.items():
        values = recalls(vectors, images, correct)
        cosine = np.sum(vectors * baseline, axis=1)
        report["variants"][name] = {
            "path": None if name == "fp32-77" else str(dict(args.candidate)[name]),
            "recall": {f"R@{k}": float(v) for k, v in zip(KS, values)},
            "delta_vs_fp32_77": {f"R@{k}": float(v) for k, v in zip(KS, values - reference)},
            "cosine_vs_fp32_77": {"mean": float(cosine.mean()), "min": float(cosine.min())},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
