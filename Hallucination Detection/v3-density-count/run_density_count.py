"""Predict final count from 20% Block 20 PCA48 heatmaps and point labels.

The visual PCA basis is fixed and includes reference images from every split.
Reference IDs are never scored. Models receive RGB heatmaps only; requested
counts and class names are used exclusively to report derived correctness.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


MODELS = ("direct-cnn", "point-unet")


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("input"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--task", type=int, choices=range(6), required=True,
                   help="0..4: held-out development fold; 5: final test")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def load_data(root: Path):
    manifest_text = (root / "manifest.js").read_text(encoding="utf-8-sig")
    prefix = "window.HEATMAP_ANNOTATION_MANIFEST = "
    if not manifest_text.startswith(prefix):
        raise ValueError("Unexpected viewer manifest")
    manifest = json.loads(manifest_text[len(prefix):].strip().removesuffix(";"))
    exported = json.loads((root / "annotations.json").read_text(encoding="utf-8-sig"))
    reviews = json.loads((root / "final_reviews.json").read_text(encoding="utf-8-sig"))
    with (root / "splits.csv").open(encoding="utf-8-sig", newline="") as f:
        splits = list(csv.DictReader(f))
    by_annotation = {(a["id"], a["stage"]): a for a in exported["annotations"]}
    by_review = {r["id"]: r for r in reviews}
    by_split = {r["id"]: r for r in splits}
    reference = set(manifest["basis_reference_ids"])
    if len(manifest["cards"]) != 540 or len(by_annotation) != 540 or len(by_review) != 600 or len(by_split) != 600:
        raise ValueError("Unexpected dataset size or duplicate ID")
    images, maps, rows = [], [], []
    yy, xx = np.mgrid[:48, :48].astype(np.float32)
    for card in manifest["cards"]:
        id_ = card["id"]
        a = by_annotation[(id_, 20)]
        review, split = by_review[id_], by_split[id_]
        if a["object_class"] != card["object_class"] or review["object_class"] != card["object_class"]:
            raise ValueError(f"Class mismatch: {id_}")
        if split["object_class"] != card["object_class"] or int(split["target_count"]) != review["target_count"]:
            raise ValueError(f"Split mismatch: {id_}")
        if split["split"] not in ("dev", "test") or (split["split"] == "dev" and split["fold"] not in "01234"):
            raise ValueError(f"Invalid split: {id_}")
        if a["uncountable"]:
            continue
        count = a["apparent_count"]
        points = a["points"]
        if not isinstance(count, int) or count < 0 or len(points) != count:
            raise ValueError(f"Incomplete count or center dots: {id_}")
        path = root / "images" / Path(card["image"]).name
        with Image.open(path) as img:
            if img.size != (48, 48):
                raise ValueError(f"Unexpected image size: {path}")
            images.append(np.asarray(img.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0)
        density = np.zeros((48, 48), dtype=np.float32)
        for px, py in points:
            if not (0 <= px < 48 and 0 <= py < 48):
                raise ValueError(f"Point outside heatmap: {id_}")
            bump = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 1.5 ** 2))
            density += bump / bump.sum()  # Every center contributes exactly one.
        maps.append(density[None])
        rows.append({"id": id_, "class": card["object_class"], "target": int(review["target_count"]),
                     "heatmap_count": count, "final_count": review["observed_count"],
                     "final_status": review["annotation_status"], "split": split["split"],
                     "fold": split["fold"], "basis_reference": id_ in reference})
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(maps)), rows, reference


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU())


class DirectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(block(3, 16), nn.AvgPool2d(2), block(16, 32),
                                 nn.AvgPool2d(2), block(32, 64), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).flatten()


class PointUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.bridge = block(3, 16), block(16, 32), block(32, 64)
        self.dec2, self.dec1 = block(96, 32), block(48, 16)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, -7.0)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.avg_pool2d(a, 2))
        c = self.bridge(F.avg_pool2d(b, 2))
        d = self.dec2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        d = self.dec1(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        return F.softplus(self.out(d))


def fit_predict(model_name: str, images: torch.Tensor, density: torch.Tensor,
                rows: list[dict], train: list[int], evaluate: list[int], args, device):
    random.seed(args.seed + args.task)
    np.random.seed(args.seed + args.task)
    torch.manual_seed(args.seed + args.task)
    torch.cuda.manual_seed_all(args.seed + args.task)
    model = (DirectCNN() if model_name == "direct-cnn" else PointUNet()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for ids in torch.randperm(len(train)).split(args.batch_size):
            take = [train[i] for i in ids.tolist()]
            x = images[take].to(device).clone()
            target = density[take].to(device).clone()
            flip = torch.rand(len(take), device=device) < 0.5
            if flip.any():
                x[flip] = x[flip].flip(-1)
                target[flip] = target[flip].flip(-1)
            opt.zero_grad(set_to_none=True)
            if model_name == "direct-cnn":
                prediction = model(x)
                loss = F.smooth_l1_loss(prediction, target.sum((1, 2, 3)))
            else:
                prediction = model(x)
                count_loss = F.smooth_l1_loss(prediction.sum((1, 2, 3)), target.sum((1, 2, 3)))
                map_loss = (prediction - target).square().sum() / len(take)
                loss = count_loss + 10.0 * map_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        if (epoch + 1) % 5 == 0:
            print(f"{model_name} epoch {epoch + 1}/{args.epochs} loss={np.mean(losses):.4f}", flush=True)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(evaluate), args.batch_size):
            take = evaluate[start:start + args.batch_size]
            x = images[take].to(device)
            out = model(x)
            count = out if model_name == "direct-cnn" else out.sum((1, 2, 3))
            predictions.extend(count.cpu().tolist())
    return predictions


def auc(labels, scores):
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    if not positive or not negative:
        return None
    return sum(float(p > n) + 0.5 * float(p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def summarize(records: list[dict], model: str):
    data = [r for r in records if r["model"] == model]
    final = [r for r in data if r["final_status"] != "uncertain" and r["final_count"] is not None]
    labels = [int(r["final_count"] == r["target"]) for r in final]
    scores = [-abs(r["prediction"] - r["target"]) for r in final]
    groups = defaultdict(list)
    for r, y, score in zip(final, labels, scores):
        groups[(r["task"], r["class"], r["target"])].append((y, score))
    wins = ties = pairs = 0
    for group in groups.values():
        for y1, s1 in group:
            if not y1:
                continue
            for y0, s0 in group:
                if y0:
                    continue
                wins += s1 > s0
                ties += s1 == s0
                pairs += 1
    return {"model": model, "n_heatmap": len(data),
            "heatmap_mae": sum(abs(r["prediction"] - r["heatmap_count"]) for r in data) / len(data),
            "heatmap_exact": sum(round(r["prediction"]) == r["heatmap_count"] for r in data) / len(data),
            "n_final": len(final),
            "final_mae": sum(abs(r["prediction"] - r["final_count"]) for r in final) / len(final),
            "final_exact": sum(round(r["prediction"]) == r["final_count"] for r in final) / len(final),
            "correctness_auc": auc(labels, scores),
            "within_cell_auc": (wins + 0.5 * ties) / pairs if pairs else None,
            "within_cell_pairs": pairs}


def main():
    args = arguments()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    images, density, rows, reference = load_data(args.input_dir)
    if args.task < 5:
        train = [i for i, r in enumerate(rows) if r["split"] == "dev" and r["fold"] != str(args.task)]
        evaluate = [i for i, r in enumerate(rows) if r["split"] == "dev" and r["fold"] == str(args.task) and not r["basis_reference"]]
    else:
        train = [i for i, r in enumerate(rows) if r["split"] == "dev"]
        evaluate = [i for i, r in enumerate(rows) if r["split"] == "test" and not r["basis_reference"]]
    if not train or not evaluate or set(train) & set(evaluate):
        raise ValueError("Invalid train/evaluation split")
    print(f"task={args.task} training={len(train)} evaluating={len(evaluate)} excluded_reference={len(reference)}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; submit the GPU batch script")
    device = torch.device("cuda")
    records = []
    for model_name in MODELS:
        predictions = fit_predict(model_name, images, density, rows, train, evaluate, args, device)
        for i, value in zip(evaluate, predictions):
            records.append({**rows[i], "task": args.task, "model": model_name, "prediction": float(value)})
    for i in evaluate:
        records.append({**rows[i], "task": args.task, "model": "human-heatmap", "prediction": float(rows[i]["heatmap_count"])})
        records.append({**rows[i], "task": args.task, "model": "target-only", "prediction": float(rows[i]["target"])})
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metrics = [summarize(records, model) for model in (*MODELS, "human-heatmap", "target-only")]
    (args.output_dir / "metrics.json").write_text(json.dumps({"task": args.task, "train": len(train),
                                                               "evaluate": len(evaluate), "metrics": metrics}, indent=2),
                                                  encoding="utf-8")
    for metric in metrics:
        print(f"{metric['model']}: heatmap exact={metric['heatmap_exact']:.3f} "
              f"final exact={metric['final_exact']:.3f} AUC={metric['correctness_auc']}", flush=True)


if __name__ == "__main__":
    main()
