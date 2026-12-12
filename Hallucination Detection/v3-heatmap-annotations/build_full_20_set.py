"""Render a blinded 20% Block-20 PCA48 annotation viewer for all v3 samples."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from shutil import copyfile

import torch

from build_annotation_set import colorize


STAGE = 20
STORAGE_KEY = "sd35-block20-pca48-20pct-all-v1"


def load_plan(reviews_path: Path, prior_path: Path, basis_meta_path: Path, seed: int):
    rows = json.loads(reviews_path.read_text(encoding="utf-8-sig"))
    if len(rows) != 600 or len({r["id"] for r in rows}) != 600:
        raise ValueError("Expected 600 unique v3 reviews")
    for row in rows:
        if not row.get("image_path") or not row.get("object_class"):
            raise ValueError(f"Missing image path or class: {row.get('id')}")

    prior = json.loads(prior_path.read_text(encoding="utf-8-sig"))
    if prior.get("schema") != "sd35-block20-pca48-blind-v1":
        raise ValueError("Unexpected annotation export schema")
    by_id = {r["id"]: r for r in rows}
    carried = {}
    for annotation in prior["annotations"]:
        if annotation.get("stage") != STAGE or annotation["id"] not in by_id:
            continue
        count = annotation.get("apparent_count")
        uncountable = bool(annotation.get("uncountable"))
        if not uncountable and (not isinstance(count, int) or isinstance(count, bool)):
            continue
        if annotation.get("object_class") != by_id[annotation["id"]]["object_class"]:
            raise ValueError(f"Class mismatch in prior annotation for {annotation['id']}")
        key = f"{annotation['id']}:{STAGE}"
        if key in carried:
            raise ValueError(f"Duplicate prior annotation: {key}")
        carried[key] = {
            "apparent_count": None if uncountable else count,
            "confidence": annotation.get("confidence") or "unsure",
            "points": annotation.get("points") or [],
            "uncountable": uncountable,
        }

    basis_meta = json.loads(basis_meta_path.read_text(encoding="utf-8"))
    if basis_meta.get("feature_block") != 20 or basis_meta.get("components_kept") != 48:
        raise ValueError("Expected the frozen Block-20, 48-PC basis")
    if len(basis_meta["reference_ids"]) != 55:
        raise ValueError("Expected 55 reference samples in frozen PCA basis")

    random.Random(seed).shuffle(rows)
    return rows, carried, basis_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=Path("sd35-v3-reviews.json"))
    parser.add_argument("--prior-annotations", type=Path, default=Path("prior-annotations.json"))
    parser.add_argument("--basis", type=Path, default=Path("basis.pca48.safetensors"))
    parser.add_argument("--basis-meta", type=Path, default=Path("basis.pca48.json"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/heatmap-20-full"))
    parser.add_argument("--seed", type=int, default=2719)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    rows, carried, basis_meta = load_plan(
        args.reviews, args.prior_annotations, args.basis_meta, args.seed
    )
    print(
        f"20% cards: {len(rows)}; existing annotations: {len(carried)}; "
        f"remaining: {len(rows) - len(carried)}; PCA reference IDs in set: "
        f"{len(set(basis_meta['reference_ids']) & {r['id'] for r in rows})}",
        flush=True,
    )
    if args.plan_only:
        return
    if args.data_root is None:
        parser.error("--data-root is required to render maps")

    from safetensors import safe_open
    from safetensors.torch import load_file

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    basis = load_file(str(args.basis), device="cpu")
    mean = basis["mean"].float().to(device)
    components = basis["components"].float().to(device)
    scale = float(basis["energy_scale_shared"].item())
    if mean.shape != (1536,) or components.shape != (1536, 48) or scale <= 0:
        raise ValueError("Unexpected PCA48 basis or scale")

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            feature_path = args.data_root / Path(row["image_path"]).with_suffix(".safetensors")
            if not feature_path.is_file():
                raise FileNotFoundError(feature_path)
            with safe_open(str(feature_path), framework="pt", device="cpu") as handle:
                feature = handle.get_tensor("block20_020")
                if tuple(feature.shape) != (1536, 48, 48):
                    raise ValueError(f"Unexpected block20_020 shape for {row['id']}")
                x = feature.to(device, dtype=torch.float32).permute(1, 2, 0).reshape(-1, 1536)
                scores = (x - mean) @ components
                energy = scores.square().sum(dim=1).clamp_min(0).sqrt().reshape(48, 48)
                image_name = f"{row['id']}-020.png"
                colorize(energy.cpu().numpy(), scale).save(image_dir / image_name)
                cards.append({"id": row["id"], "stage": STAGE,
                              "object_class": row["object_class"],
                              "image": f"images/{image_name}"})
            if index % 25 == 0 or index == len(rows):
                print(f"Rendered {index}/{len(rows)} maps", flush=True)

    manifest = {
        "cards": cards,
        "pixels": 48,
        "pca_components": 48,
        "basis_reference_count": len(basis_meta["reference_ids"]),
        "basis_reference_ids": basis_meta["reference_ids"],
        "rendering": "20% shared-scale cumulative PCA energy, PCs 1-48",
        "storage_key": STORAGE_KEY,
        "export_filename": "sd35-block20-20pct-all-annotations.json",
        "default_annotations": carried,
    }
    (args.output_dir / "manifest.js").write_text(
        "window.HEATMAP_ANNOTATION_MANIFEST = " + json.dumps(manifest, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    copyfile(Path(__file__).with_name("index.html"), args.output_dir / "index.html")
    print(f"Wrote {len(cards)} blinded 20% cards to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
