"""Download and save the official ImageNet MobileNetV3-Small weights once."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights/mobilenet_v3_small_imagenet1k_v1.pth"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        torch.save(model.state_dict(), args.output)
    state = torch.load(args.output, map_location="cpu", weights_only=True)
    probe = mobilenet_v3_small(weights=None)
    probe.load_state_dict(state, strict=True)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Ready: {args.output} ({args.output.stat().st_size} bytes; SHA256 {digest})")


if __name__ == "__main__":
    main()
