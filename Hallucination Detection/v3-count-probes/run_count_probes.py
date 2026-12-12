"""Predict final visible count from one SD3.5 Medium Block 20 checkpoint.

The same label-blind split and five development folds are used at every stage.
PCA and all model fitting use only each fold's training IDs. Uncertain reviews
are excluded after split assignment. The held-out test is evaluated once per
predeclared model; use CV for any later tuning.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


STAGES = (0, 10, 20, 30, 40, 50)
MODELS = ("target", "prompt", "linear", "cnn", "conv-rfm-lite")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--pca-channels", type=int, default=48)
    parser.add_argument("--pca-pixels-per-image", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rfm-width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def load_rows(args: argparse.Namespace) -> list[dict]:
    reviews = json.loads(args.reviews.read_text(encoding="utf-8-sig"))
    with args.splits.open("r", encoding="utf-8-sig", newline="") as stream:
        splits = list(csv.DictReader(stream))
    if len(reviews) != 600 or len(splits) != 600:
        raise ValueError("Expected 600 reviews and 600 split rows")
    by_id = {s["id"]: s for s in splits}
    if len(by_id) != 600 or len({r["id"] for r in reviews}) != 600:
        raise ValueError("Duplicate IDs")
    rows = []
    for r in reviews:
        if r["id"] not in by_id:
            raise ValueError(f"Missing split for {r['id']}")
        s = by_id[r["id"]]
        if s["object_class"] != r["object_class"] or int(s["target_count"]) != int(r["target_count"]):
            raise ValueError(f"Split metadata mismatch for {r['id']}")
        if r["annotation_status"] not in ("correct", "incorrect", "uncertain"):
            raise ValueError(f"Incomplete review {r['id']}")
        if s["split"] not in ("dev", "test") or (s["split"] == "dev" and s["fold"] not in ("0", "1", "2", "3", "4")):
            raise ValueError(f"Invalid split for {r['id']}")
        if r["annotation_status"] == "uncertain":
            continue
        count = r["observed_count"]
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"Invalid observed count for {r['id']}")
        correct = "correct" if count == int(r["target_count"]) else "incorrect"
        if correct != r["annotation_status"]:
            raise ValueError(f"Count/status mismatch for {r['id']}")
        rows.append({**r, "split": s["split"], "fold": s["fold"]})
    rows.sort(key=lambda r: (r["split"] == "test", r["id"]))
    if not any(r["split"] == "test" for r in rows):
        raise ValueError("No eligible test rows")
    return rows


def prompt_matrix(rows: list[dict], device: torch.device) -> torch.Tensor:
    classes = sorted({r["object_class"] for r in rows})
    if len(classes) != 10:
        raise ValueError("Expected ten classes")
    lookup = {name: i for i, name in enumerate(classes)}
    result = torch.zeros((len(rows), 14), dtype=torch.float32, device=device)
    for i, row in enumerate(rows):
        result[i, lookup[row["object_class"]]] = 1
        result[i, 10 + int(row["target_count"]) - 3] = 1
    return result


def feature_path(root: Path, row: dict) -> Path:
    return root / Path(row["image_path"]).with_suffix(".safetensors")


def load_features(args: argparse.Namespace, rows: list[dict]) -> torch.Tensor:
    key = f"block20_{args.stage:03d}"
    result = torch.empty((len(rows), 1536, 48, 48), dtype=torch.bfloat16)
    for i, row in enumerate(rows):
        path = feature_path(args.data_root, row)
        if not path.is_file():
            raise FileNotFoundError(path)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if key not in handle.keys():
                raise KeyError(f"{key} missing in {path}")
            tensor = handle.get_tensor(key)
        if tuple(tensor.shape) != (1536, 48, 48) or not torch.isfinite(tensor.float()).all():
            raise ValueError(f"Invalid {key} tensor for {row['id']}")
        result[i].copy_(tensor)
        if (i + 1) % 100 == 0:
            print(f"Loaded {i + 1}/{len(rows)} feature maps", flush=True)
    return result


def fit_pca(raw: torch.Tensor, fit_ids: list[int], args: argparse.Namespace,
            device: torch.device, fit_seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit channel PCA to spatial tokens sampled from training images only."""
    generator = torch.Generator().manual_seed(fit_seed)
    tokens = []
    for i in fit_ids:
        positions = torch.randperm(48 * 48, generator=generator)[:args.pca_pixels_per_image]
        tokens.append(raw[i].reshape(1536, -1)[:, positions].T.float())
    x = torch.cat(tokens).to(device)
    mean = x.mean(dim=0)
    centered = x - mean
    covariance = centered.T @ centered / (len(x) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    values = eigenvalues[-args.pca_channels:].flip(0).clamp_min(1e-6)
    basis = eigenvectors[:, -args.pca_channels:].flip(1).contiguous()
    # Whitening balances high- and low-variance channels for the downstream models.
    scale = values.sqrt().clamp_min(values[0].sqrt() * 0.03)
    return mean, basis, scale


def project_pca(raw: torch.Tensor, mean: torch.Tensor, basis: torch.Tensor,
                scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    projected = torch.empty((len(raw), basis.shape[1], 48, 48), dtype=torch.float16)
    for start in range(0, len(raw), 8):
        x = raw[start:start + 8].to(device=device, dtype=torch.float32)
        x = x - mean[None, :, None, None]
        z = torch.einsum("bchw,ck->bkhw", x, basis) / scale[None, :, None, None]
        projected[start:start + 8].copy_(z.clamp(-12, 12).half().cpu())
    return projected


def ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float = 0.5) -> dict:
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.05)
    z = (x - mean) / std / math.sqrt(x.shape[1])
    bias = y.mean()
    kernel = z @ z.T
    alpha = torch.linalg.solve(kernel + lam * torch.eye(len(x), device=x.device), y - bias)
    return {"mean": mean, "std": std, "weight": z.T @ alpha, "bias": bias}


def ridge_apply(x: torch.Tensor, fit: dict) -> torch.Tensor:
    z = (x - fit["mean"]) / fit["std"] / math.sqrt(x.shape[1])
    return z @ fit["weight"] + fit["bias"]


def baseline_predict(rows: list[dict], fit_ids: list[int], eval_ids: list[int],
                     method: str) -> list[float]:
    if method == "target":
        return [float(rows[i]["target_count"]) for i in eval_ids]
    by_cell: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in fit_ids:
        row = rows[i]
        by_cell[(row["object_class"], int(row["target_count"]))].append(
            int(row["observed_count"]) - int(row["target_count"]))
    return [float(rows[i]["target_count"]) +
            sum(by_cell[(rows[i]["object_class"], int(rows[i]["target_count"]))]) /
            len(by_cell[(rows[i]["object_class"], int(rows[i]["target_count"]))])
            for i in eval_ids]


class SmallCNN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(96 * 9 + 14, 128), nn.SiLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.features(image), prompt), dim=1)).squeeze(-1)


def cnn_predict(x: torch.Tensor, prompt: torch.Tensor, residual: torch.Tensor,
                fit_ids: list[int], eval_ids: list[int], args: argparse.Namespace,
                device: torch.device, fit_seed: int) -> list[float]:
    random.seed(fit_seed)
    torch.manual_seed(fit_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fit_seed)
    model = SmallCNN(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-2)
    train_x = x[fit_ids].to(device=device, dtype=torch.float32)
    train_p = prompt[fit_ids]
    train_y = residual[fit_ids]
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(fit_ids), device=device)
        for indices in permutation.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(train_x[indices], train_p[indices])
            loss = F.smooth_l1_loss(prediction, train_y[indices])
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 4 == 0:
            print(f"    CNN epoch {epoch + 1}/{args.epochs} train Huber={loss.item():.3f}", flush=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for chunk in [eval_ids[i:i + args.batch_size] for i in range(0, len(eval_ids), args.batch_size)]:
            outputs.extend(model(x[chunk].to(device=device, dtype=torch.float32), prompt[chunk]).cpu().tolist())
    return outputs


def patch_grid(x: torch.Tensor) -> torch.Tensor:
    # 3x3 patches at 12x12 positions, keeping a coarse spatial layout.
    return F.unfold(x, kernel_size=3, padding=1, stride=4).transpose(1, 2)


def random_conv_features(patches: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    n, positions, _ = patches.shape
    z = F.relu(patches @ filters / math.sqrt(filters.shape[0]))
    z = z.reshape(n, 12, 12, filters.shape[1]).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(z, (2, 2)).flatten(1)


def conv_rfm_lite_predict(x: torch.Tensor, prompt: torch.Tensor, residual: torch.Tensor,
                          fit_ids: list[int], eval_ids: list[int], args: argparse.Namespace,
                          device: torch.device, fit_seed: int) -> list[float]:
    """Finite random-convolution RFM surrogate with one AGOP metric update.

    This follows the recursive metric-learning idea but does not reproduce the
    reference ConvRFM's infinite-width convolutional NTK.
    """
    torch.manual_seed(fit_seed)
    train_patches = patch_grid(x[fit_ids].to(device=device, dtype=torch.float32))
    eval_patches = patch_grid(x[eval_ids].to(device=device, dtype=torch.float32))
    dimension = train_patches.shape[-1]
    random_filters = torch.randn((dimension, args.rfm_width), device=device)

    def features(patches: torch.Tensor, filters: torch.Tensor, indices: list[int]) -> torch.Tensor:
        image_features = random_conv_features(patches, filters)
        return torch.cat((image_features, prompt[indices]), dim=1)

    train_x = features(train_patches, random_filters, fit_ids)
    first_fit = ridge_fit(train_x, residual[fit_ids])
    patches_for_agop = train_patches.detach().requires_grad_(True)
    prediction = ridge_apply(features(patches_for_agop, random_filters, fit_ids), first_fit)
    gradients = torch.autograd.grad(prediction.sum(), patches_for_agop)[0]
    g = gradients.reshape(-1, dimension)
    agop = g.T @ g / len(g)
    trace = torch.trace(agop)
    if trace <= 0 or not torch.isfinite(trace):
        raise ValueError("Degenerate ConvRFM AGOP")
    metric = 0.5 * torch.eye(dimension, device=device) + 0.5 * agop * (dimension / trace)
    eigenvalues, eigenvectors = torch.linalg.eigh(metric)
    sqrt_metric = (eigenvectors * eigenvalues.clamp_min(1e-6).sqrt()) @ eigenvectors.T
    adapted_filters = sqrt_metric @ random_filters
    final_fit = ridge_fit(features(train_patches, adapted_filters, fit_ids), residual[fit_ids])
    return ridge_apply(features(eval_patches, adapted_filters, eval_ids), final_fit).detach().cpu().tolist()


def feature_predict(method: str, x: torch.Tensor, prompt: torch.Tensor,
                    residual: torch.Tensor, fit_ids: list[int], eval_ids: list[int],
                    args: argparse.Namespace, device: torch.device, fit_seed: int) -> list[float]:
    if method == "cnn":
        return cnn_predict(x, prompt, residual, fit_ids, eval_ids, args, device, fit_seed)
    if method == "conv-rfm-lite":
        return conv_rfm_lite_predict(x, prompt, residual, fit_ids, eval_ids, args, device, fit_seed)
    pooled = F.adaptive_avg_pool2d(x.float(), (8, 8)).flatten(1).to(device)
    features = torch.cat((pooled, prompt), dim=1)
    fit = ridge_fit(features[fit_ids], residual[fit_ids])
    return ridge_apply(features[eval_ids], fit).cpu().tolist()


def auc(labels: list[int], scores: list[float]) -> float | None:
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def metrics(records: list[dict]) -> dict:
    exact = [int(r["count_rounded"] == r["observed_count"]) for r in records]
    correct = [int(r["observed_count"] == r["target_count"]) for r in records]
    predicted_correct = [int(r["count_rounded"] == r["target_count"]) for r in records]
    scores = [float(r["correct_score"]) for r in records]
    pos = [int(p == y) for p, y in zip(predicted_correct, correct) if y]
    neg = [int(p == y) for p, y in zip(predicted_correct, correct) if not y]
    by_cell: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        # CV predictions from different folds come from different fitted models.
        # Compare generations only when the prompt cell AND fitted model match.
        fold = r["fold"] if r["split"] == "dev" else "test"
        by_cell[(r["object_class"], r["target_count"], fold)].append(i)
    cell_wins = 0.0
    cell_pairs = 0
    for indices in by_cell.values():
        p = [i for i in indices if correct[i]]
        n = [i for i in indices if not correct[i]]
        cell_wins += sum((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j]) for i in p for j in n)
        cell_pairs += len(p) * len(n)
    return {
        "n": len(records), "correct": sum(correct), "incorrect": len(records) - sum(correct),
        "count_mae": sum(abs(r["count_prediction"] - r["observed_count"]) for r in records) / len(records),
        "count_exact": sum(exact) / len(records),
        "count_within_one": sum(abs(r["count_rounded"] - r["observed_count"]) <= 1 for r in records) / len(records),
        "correctness_accuracy": sum(int(p == y) for p, y in zip(predicted_correct, correct)) / len(records),
        "correctness_balanced_accuracy": (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2 if pos and neg else None,
        "correctness_auroc": auc(correct, scores),
        "within_cell_auroc": cell_wins / cell_pairs if cell_pairs else None,
        "within_cell_pairs": cell_pairs,
    }


def prediction_row(row: dict, prediction: float, method: str, stage: int) -> dict:
    rounded = max(0, min(12, int(math.floor(prediction + 0.5))))
    return {
        "id": row["id"], "split": row["split"], "fold": row["fold"],
        "stage": stage, "model": method, "object_class": row["object_class"],
        "target_count": int(row["target_count"]), "observed_count": int(row["observed_count"]),
        "count_prediction": float(prediction), "count_rounded": rounded,
        "correct_score": -abs(float(prediction) - int(row["target_count"])),
    }


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = arguments()
    if len(set(args.models)) != len(args.models) or not 1 <= args.pca_channels <= 128:
        raise ValueError("Duplicate model or invalid PCA dimension")
    if args.pca_pixels_per_image < 1 or args.epochs < 1 or args.batch_size < 1 or args.rfm_width < 1:
        raise ValueError("Invalid training settings")
    rows = load_rows(args)
    dev_ids = [i for i, r in enumerate(rows) if r["split"] == "dev"]
    test_ids = [i for i, r in enumerate(rows) if r["split"] == "test"]
    folds = [[i for i in dev_ids if rows[i]["fold"] == str(fold)] for fold in range(5)]
    if not all(folds) or not all(any(i not in fold for i in dev_ids) for fold in folds):
        raise ValueError("Invalid development folds")
    print(f"Stage {args.stage}%: {len(dev_ids)} dev, {len(test_ids)} held-out test; "
          f"{600 - len(rows)} uncertain excluded", flush=True)
    if args.validate_only:
        for row in rows:
            if not feature_path(args.data_root, row).is_file():
                raise FileNotFoundError(feature_path(args.data_root, row))
        print("All eligible tensor paths exist", flush=True)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    prompt = prompt_matrix(rows, device)
    residual = torch.tensor([int(r["observed_count"]) - int(r["target_count"]) for r in rows],
                            dtype=torch.float32, device=device)
    needs_features = any(model not in ("target", "prompt") for model in args.models)
    raw = load_features(args, rows) if needs_features else None
    reduced_by_fold = {}
    if needs_features:
        for fold_number in range(6):
            eval_ids = folds[fold_number] if fold_number < 5 else test_ids
            excluded = set(eval_ids)
            fit_ids = [i for i in dev_ids if i not in excluded]
            print(f"Fitting train-only PCA for {'fold ' + str(fold_number) if fold_number < 5 else 'held-out fit'}", flush=True)
            mean, basis, scale = fit_pca(raw, fit_ids, args, device,
                                         args.seed + args.stage * 100 + fold_number)
            reduced_by_fold[fold_number] = project_pca(raw, mean, basis, scale, device)
        del raw
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps({
        **vars(args), "data_root": str(args.data_root), "reviews": str(args.reviews),
        "splits": str(args.splits), "output_dir": str(args.output_dir),
        "device_resolved": str(device), "dev_count": len(dev_ids), "test_count": len(test_ids),
        "uncertain_excluded": 600 - len(rows),
    }, indent=2) + "\n", encoding="utf-8")
    predictions = []
    summaries = []
    for method in args.models:
        print(f"Model {method}", flush=True)
        oof: dict[int, float] = {}
        test_predictions: list[float] = []
        for fold_number in range(6):
            if fold_number < 5:
                eval_ids = folds[fold_number]
                excluded = set(eval_ids)
                fit_ids = [i for i in dev_ids if i not in excluded]
            else:
                eval_ids = test_ids
                fit_ids = dev_ids
            print(f"  {'fold ' + str(fold_number) if fold_number < 5 else 'held-out fit'}: "
                  f"{len(fit_ids)} fit, {len(eval_ids)} eval", flush=True)
            if method in ("target", "prompt"):
                count_predictions = baseline_predict(rows, fit_ids, eval_ids, method)
            else:
                fit_seed = args.seed + args.stage * 1000 + fold_number
                predicted_residual = feature_predict(method, reduced_by_fold[fold_number], prompt, residual, fit_ids,
                                                     eval_ids, args, device, fit_seed)
                count_predictions = [float(rows[i]["target_count"]) + delta
                                     for i, delta in zip(eval_ids, predicted_residual)]
            if fold_number < 5:
                oof.update(zip(eval_ids, count_predictions))
            else:
                test_predictions = count_predictions
        if len(oof) != len(dev_ids) or len(test_predictions) != len(test_ids):
            raise RuntimeError(f"Incomplete predictions for {method}")
        cv_records = [prediction_row(rows[i], oof[i], method, args.stage) for i in dev_ids]
        test_records = [prediction_row(rows[i], p, method, args.stage)
                        for i, p in zip(test_ids, test_predictions)]
        predictions.extend(cv_records + test_records)
        cv_metrics = metrics(cv_records)
        test_metrics = metrics(test_records)
        summaries.append({"stage": args.stage, "model": method, "cv": cv_metrics, "test": test_metrics})
        print(f"  CV count MAE={cv_metrics['count_mae']:.3f}, exact={cv_metrics['count_exact']:.3f}, "
              f"within-cell AUC={cv_metrics['within_cell_auroc']:.3f}; "
              f"test count MAE={test_metrics['count_mae']:.3f}", flush=True)
        write_csv(args.output_dir / "predictions.csv", predictions)
        (args.output_dir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
