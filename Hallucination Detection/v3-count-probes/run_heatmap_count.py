"""Count objects from Block 20 cumulative PCA-energy maps, using development CV only.

The displayed viewer's 55-reference-image PCA basis is not used: each validation fold
fits its own PCA and normalization using only that fold's training examples.
The vision model never receives the requested count or class as input.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from run_count_probes import fit_pca, load_features, load_rows, metrics


STAGES = (0, 10, 20, 30, 40, 50)
COUNT_VALUES = tuple(range(2, 10))  # all eligible observed labels in this dataset
COUNT_INDEX = {count: index for index, count in enumerate(COUNT_VALUES)}
ENERGY_CUTOFFS = (3, 12, 48)
HEATMAP_CHANNELS = {
    "energy-3": (0,),
    "energy-12": (1,),
    "energy-48": (2,),
    "energy-all": (0, 1, 2),
}
METHODS = ("target", "prompt-hist", *HEATMAP_CHANNELS)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--pca-channels", type=int, default=48)
    parser.add_argument("--pca-pixels-per-image", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def energy_maps(raw: torch.Tensor, mean: torch.Tensor, basis: torch.Tensor,
                fit_ids: list[int], device: torch.device) -> torch.Tensor:
    """Viewer's cumulative score norm at PC 3/12/48, with train-only scaling."""
    result = torch.empty((len(raw), len(ENERGY_CUTOFFS), 48, 48), dtype=torch.float32)
    for start in range(0, len(raw), 8):
        x = raw[start:start + 8].to(device=device, dtype=torch.float32)
        scores = torch.einsum("bchw,ck->bkhw", x - mean[None, :, None, None], basis)
        squared = scores.square().cumsum(dim=1)
        channels = [squared[:, k - 1].clamp_min(0).sqrt() for k in ENERGY_CUTOFFS]
        result[start:start + 8].copy_(torch.log1p(torch.stack(channels, dim=1)).cpu())
    train = result[fit_ids]
    center = train.mean(dim=(0, 2, 3), keepdim=True)
    scale = train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
    return ((result - center) / scale).clamp(-6, 6)


class HeatmapCNN(nn.Module):
    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, len(COUNT_VALUES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def cnn_predict(maps: torch.Tensor, rows: list[dict], fit_ids: list[int],
                eval_ids: list[int], args: argparse.Namespace,
                device: torch.device, fold: int) -> torch.Tensor:
    seed = args.seed + 1000 * args.stage + fold
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = HeatmapCNN(maps.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-2)
    x = maps[fit_ids].to(device)
    y = torch.tensor([COUNT_INDEX[int(rows[i]["observed_count"])] for i in fit_ids], device=device)
    for epoch in range(args.epochs):
        model.train()
        for selection in torch.randperm(len(fit_ids), device=device).split(args.batch_size):
            batch = x[selection]
            # A horizontal reflection preserves count and encourages layout robustness.
            flip = torch.rand(len(selection), device=device) < 0.5
            if flip.any():
                batch[flip] = batch[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[selection])
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 8 == 0:
            print(f"    epoch {epoch + 1}/{args.epochs} final-batch CE={loss.item():.3f}", flush=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(eval_ids), args.batch_size):
            part = eval_ids[start:start + args.batch_size]
            outputs.append(model(maps[part].to(device)).softmax(dim=1).cpu())
    return torch.cat(outputs, dim=0)


def baseline_probs(rows: list[dict], fit_ids: list[int], eval_ids: list[int],
                   method: str) -> torch.Tensor:
    result = torch.zeros((len(eval_ids), len(COUNT_VALUES)), dtype=torch.float32)
    if method == "target":
        for j, i in enumerate(eval_ids):
            result[j, COUNT_INDEX[int(rows[i]["target_count"])]] = 1
        return result
    hist: dict[tuple[str, int], torch.Tensor] = {}
    for i in fit_ids:
        key = (rows[i]["object_class"], int(rows[i]["target_count"]))
        if key not in hist:
            hist[key] = torch.zeros(len(COUNT_VALUES))
        hist[key][COUNT_INDEX[int(rows[i]["observed_count"])]] += 1
    for j, i in enumerate(eval_ids):
        key = (rows[i]["object_class"], int(rows[i]["target_count"]))
        if key not in hist:
            raise ValueError(f"No training examples for prompt cell {key}")
        result[j] = hist[key] / hist[key].sum()
    return result


def prediction_row(row: dict, probabilities: torch.Tensor, method: str,
                   stage: int) -> dict:
    target = int(row["target_count"])
    return {
        "id": row["id"], "split": row["split"], "fold": row["fold"],
        "stage": stage, "model": method, "object_class": row["object_class"],
        "target_count": target, "observed_count": int(row["observed_count"]),
        "count_prediction": float((probabilities * torch.tensor(COUNT_VALUES)).sum()),
        "count_rounded": COUNT_VALUES[int(probabilities.argmax())],
        "correct_score": float(probabilities[COUNT_INDEX[target]]),
    }


def main() -> None:
    args = arguments()
    if args.pca_channels != 48 or args.pca_pixels_per_image < 1:
        raise ValueError("Heatmap channels require exactly 48 PCs and positive pixel sampling")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    rows = [row for row in load_rows(args) if row["split"] == "dev"]
    if len(rows) != 432 or any(int(row["observed_count"]) not in COUNT_INDEX for row in rows):
        raise ValueError("Unexpected development labels")
    if any(int(row["target_count"]) not in COUNT_INDEX for row in rows):
        raise ValueError("Requested count lies outside classifier labels")
    folds = [[i for i, row in enumerate(rows) if row["fold"] == str(f)] for f in range(5)]
    if not all(folds):
        raise ValueError("Empty development fold")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.validate_only:
        from run_count_probes import feature_path
        for row in rows:
            if not feature_path(args.data_root, row).is_file():
                raise FileNotFoundError(feature_path(args.data_root, row))
        print(f"Validated {len(rows)} eligible development tensor paths for stage {args.stage}%")
        return
    raw = load_features(args, rows)
    by_method: dict[str, dict[int, dict]] = {method: {} for method in METHODS}
    for fold, eval_ids in enumerate(folds):
        held_out = set(eval_ids)
        fit_ids = [i for i in range(len(rows)) if i not in held_out]
        print(f"Stage {args.stage}%, fold {fold + 1}/5: "
              f"train={len(fit_ids)}, validation={len(eval_ids)}", flush=True)
        for method in ("target", "prompt-hist"):
            probabilities = baseline_probs(rows, fit_ids, eval_ids, method)
            for j, i in enumerate(eval_ids):
                by_method[method][i] = prediction_row(rows[i], probabilities[j], method, args.stage)
        mean, basis, _ = fit_pca(raw, fit_ids, args, device,
                                 args.seed + 100 * args.stage + fold)
        maps = energy_maps(raw, mean, basis, fit_ids, device)
        for method, channel_ids in HEATMAP_CHANNELS.items():
            print(f"  training {method}", flush=True)
            probabilities = cnn_predict(maps[:, list(channel_ids)], rows, fit_ids, eval_ids,
                                        args, device, fold)
            for j, i in enumerate(eval_ids):
                by_method[method][i] = prediction_row(rows[i], probabilities[j], method, args.stage)
        del maps
    output = []
    summaries = []
    for method in METHODS:
        by_id = by_method[method]
        if len(by_id) != len(rows):
            raise RuntimeError(f"Missing out-of-fold predictions for {method}")
        records = [by_id[i] for i in range(len(rows))]
        m = metrics(records)  # same-fold within-cell comparison in local version
        summaries.append({"stage": args.stage, "model": method, "cv": m})
        output.extend(records)
        print(f"  CV count MAE={m['count_mae']:.3f}, exact={m['count_exact']:.3f}, "
              f"correctness AUC={m['correctness_auroc']:.3f}, "
              f"same-fold cell AUC={m['within_cell_auroc']:.3f} "
              f"({m['within_cell_pairs']} pairs)", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps({
        **vars(args), "data_root": str(args.data_root), "reviews": str(args.reviews),
        "splits": str(args.splits), "output_dir": str(args.output_dir),
        "device_resolved": str(device), "models": METHODS, "energy_cutoffs": ENERGY_CUTOFFS,
        "heatmap_channels": HEATMAP_CHANNELS,
        "count_values": COUNT_VALUES,
        "development_examples": len(rows), "test_used": False,
    }, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (args.output_dir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
