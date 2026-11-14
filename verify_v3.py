"""Verify every expected v3 image, metadata record, and tensor header."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_v3 import EARLY_PERCENTAGES, LATENT_PERCENTAGES, SHARDS, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--block", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.limit <= 600:
        raise ValueError("--limit must be 1-600")

    from PIL import Image
    from safetensors import safe_open

    samples = read_manifest(args.manifest)[:args.limit]
    expected_keys = {f"latent_{p:03d}" for p in LATENT_PERCENTAGES}
    expected_keys |= {f"block{args.block:02d}_{p:03d}" for p in EARLY_PERCENTAGES}
    problems = []
    bytes_total = 0
    for index, sample in enumerate(samples):
        stem = sample["id"]
        folder = args.output_root / f"cell-{index % SHARDS:02d}"
        tensor_path = folder / f"{stem}.safetensors"
        png_path = folder / f"{stem}.png"
        metadata_path = folder / f"{stem}.json"
        missing = [str(p) for p in (tensor_path, png_path, metadata_path) if not p.is_file()]
        if missing:
            problems.append(f"{stem}: missing {', '.join(missing)}")
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            for key in ("id", "prompt", "object_class", "target_count", "replicate", "seed"):
                if metadata.get(key) != sample[key]:
                    raise ValueError(f"metadata mismatch: {key}")
            if metadata.get("feature_block") != args.block:
                raise ValueError("feature block mismatch")
            with Image.open(png_path) as image:
                if image.size != (1024, 1024):
                    raise ValueError(f"image size {image.size}")
                image.verify()
            with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
                if set(handle.keys()) != expected_keys:
                    raise ValueError(f"tensor keys {sorted(handle.keys())}")
                for key in expected_keys:
                    shape = handle.get_slice(key).get_shape()
                    if key.startswith("latent_") and shape != [16, 128, 128]:
                        raise ValueError(f"{key} shape {shape}")
                    if key.startswith("block") and shape[1:] != [48, 48]:
                        raise ValueError(f"{key} shape {shape}")
            bytes_total += sum(p.stat().st_size for p in (tensor_path, png_path, metadata_path))
        except (OSError, ValueError) as error:
            problems.append(f"{stem}: {error}")
    print(f"Verified {len(samples) - len(problems)}/{len(samples)} samples; {bytes_total / 2**30:.2f} GiB")
    for problem in problems[:30]:
        print(problem)
    if len(problems) > 30:
        print(f"... {len(problems) - 30} more problems")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
