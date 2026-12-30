#!/usr/bin/env python3
"""Convert the pinned OpenCLIP vision encoder to a batch-8 FP16 Core ML package."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.7.0", "torchvision==0.22.0", "open_clip_torch==3.3.0",
#     "coremltools==9.0", "numpy==2.2.6",
# ]
# ///

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import open_clip
import torch

from verify_reference import (
    MODEL_NAME,
    OPENCLIP_REVISION,
    OPENCLIP_WEIGHTS_SHA256,
    require_sha256,
    sha256,
)

SHAPE = (8, 3, 256, 256)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip-weights", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output_dir / "datacomp_vision_fp16.mlpackage"
    if destination.exists():
        parser.error(f"package already exists: {destination}")
    require_sha256(args.openclip_weights, OPENCLIP_WEIGHTS_SHA256)
    print(MODEL_NAME, OPENCLIP_REVISION, OPENCLIP_WEIGHTS_SHA256)

    # coremltools cannot convert PyTorch's fused _native_multi_head_attention.
    torch.backends.mha.set_fastpath_enabled(False)
    model = open_clip.create_model(MODEL_NAME, pretrained=str(args.openclip_weights)).eval()
    # Trace the visual tower directly to preserve the unnormalized projection.
    example = torch.zeros(SHAPE, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model.visual, example)
    package = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="pixels", shape=SHAPE, dtype=np.float32)],
        outputs=[ct.TensorType(name="embedding", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS12,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    package.save(str(destination))
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            print(path.relative_to(destination), path.stat().st_size, sha256(path))


if __name__ == "__main__":
    main()
