"""Render a blinded Block-20 PCA48-energy annotation set on Delta."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image
import torch


STAGES = (0, 10, 20, 30, 40, 50)
ANCHORS = np.array(
    [[13, 8, 30], [48, 26, 101], [32, 110, 151],
     [40, 177, 139], [244, 230, 87]], dtype=np.float32,
)


def select_rows(reviews_path: Path, splits_path: Path, basis_meta_path: Path, seed: int) -> list[dict]:
    reviews = json.loads(reviews_path.read_text(encoding="utf-8-sig"))
    with splits_path.open(encoding="utf-8-sig", newline="") as stream:
        splits = {row["id"]: row for row in csv.DictReader(stream)}
    reference_ids = set(json.loads(basis_meta_path.read_text(encoding="utf-8"))["reference_ids"])
    if len(reviews) != 600 or len(splits) != 600:
        raise ValueError("Expected the complete 600-sample v3 reviews and splits")
    cells: dict[tuple[str, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in reviews:
        split = splits[row["id"]]
        if row["id"] in reference_ids or split["split"] != "dev" or row["annotation_status"] == "uncertain":
            continue
        if row["object_class"] != split["object_class"] or int(row["target_count"]) != int(split["target_count"]):
            raise ValueError(f"Review/split mismatch for {row['id']}")
        cells[(row["object_class"], int(row["target_count"]))][row["annotation_status"]].append(row)
    if len(cells) != 40:
        raise ValueError(f"Expected 40 object/count cells, found {len(cells)}")
    rng = random.Random(seed)
    selected = []
    for cell, groups in sorted(cells.items()):
        for group in groups.values():
            rng.shuffle(group)
        # Include one correct and one incorrect trajectory when available.
        if groups["correct"] and groups["incorrect"]:
            chosen = [groups["correct"][0], groups["incorrect"][0]]
        else:
            eligible = groups["correct"] + groups["incorrect"]
            if len(eligible) < 2:
                raise ValueError(f"Too few eligible samples in {cell}")
            chosen = eligible[:2]
        selected.extend(chosen)
    if len(selected) != 80 or len({r["id"] for r in selected}) != 80:
        raise ValueError("Selection is incomplete or contains duplicate IDs")
    return selected


def colorize(energy: np.ndarray, scale: float) -> Image.Image:
    t = np.clip(energy / scale, 0, 1)
    position = t * (len(ANCHORS) - 1)
    left = np.minimum(position.astype(np.int32), len(ANCHORS) - 2)
    fraction = (position - left)[..., None]
    colors = ANCHORS[left] * (1 - fraction) + ANCHORS[left + 1] * fraction
    return Image.fromarray(np.rint(colors).astype(np.uint8), "RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=Path("sd35-v3-reviews.json"))
    parser.add_argument("--splits", type=Path, default=Path("splits.csv"))
    parser.add_argument("--basis", type=Path, default=Path("basis.pca48.safetensors"))
    parser.add_argument("--basis-meta", type=Path, default=Path("basis.pca48.json"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/heatmap-annotation-80"))
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    selected = select_rows(args.reviews, args.splits, args.basis_meta, args.seed)
    print(f"Selected {len(selected)} development samples across 40 cells; "
          f"correct/incorrect: {dict(Counter(r['annotation_status'] for r in selected))}", flush=True)
    if args.plan_only:
        return
    if args.data_root is None:
        parser.error("--data-root is required to render maps")
    from safetensors import safe_open
    from safetensors.torch import load_file
    basis = load_file(str(args.basis), device="cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    mean = basis["mean"].float().to(device)
    components = basis["components"].float().to(device)
    scale = float(basis["energy_scale_shared"].item())
    if mean.shape != (1536,) or components.shape != (1536, 48) or scale <= 0:
        raise ValueError("Unexpected PCA48 basis or scale")
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for sample_index, row in enumerate(selected, 1):
        feature_path = args.data_root / Path(row["image_path"]).with_suffix(".safetensors")
        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)
        with safe_open(str(feature_path), framework="pt", device="cpu") as handle:
            for stage in STAGES:
                key = f"block20_{stage:03d}"
                feature = handle.get_tensor(key)
                if tuple(feature.shape) != (1536, 48, 48):
                    raise ValueError(f"Unexpected {key} shape for {row['id']}")
                x = feature.to(device, dtype=torch.float32).permute(1, 2, 0).reshape(-1, 1536)
                scores = (x - mean) @ components
                energy = scores.square().sum(dim=1).clamp_min(0).sqrt().reshape(48, 48)
                image_name = f"{row['id']}-{stage:03d}.png"
                colorize(energy.cpu().numpy(), scale).save(image_dir / image_name)
                cards.append({"id": row["id"], "stage": stage,
                              "object_class": row["object_class"],
                              "image": f"images/{image_name}"})
        if sample_index % 10 == 0:
            print(f"Rendered {sample_index}/{len(selected)} samples", flush=True)
    random.Random(args.seed + 1).shuffle(cards)
    manifest = {"cards": cards, "pixels": 48, "pca_components": 48,
                "basis_reference_count": len(json.loads(args.basis_meta.read_text())["reference_ids"]),
                "rendering": "shared-scale cumulative PCA energy, same color ramp as v3 viewer"}
    (args.output_dir / "manifest.js").write_text(
        "window.HEATMAP_ANNOTATION_MANIFEST = " + json.dumps(manifest, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    copyfile(Path(__file__).with_name("index.html"), args.output_dir / "index.html")
    print(f"Wrote {len(cards)} blinded stage cards to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
