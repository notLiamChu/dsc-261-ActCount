"""Predict final numerical correctness from a prompt and Block 20 features.

Development CV only. PCA and normalization are refit on each training fold.
The held-out v3 test split is never loaded into model fitting or evaluation.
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
from torch import nn
from torch.nn import functional as F

from run_count_probes import auc, feature_path, fit_pca, load_features, load_rows, project_pca, prompt_matrix
from run_heatmap_count import baseline_probs, energy_maps


STAGES = (0, 10, 20, 30, 40, 50)
MODELS = ("prompt-hist", "prompt-mlp", "energy+prompt", "signed48+prompt")
COUNT_VALUES = tuple(range(2, 10))
COUNT_INDEX = {count: index for index, count in enumerate(COUNT_VALUES)}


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


class PromptMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        return self.net(prompt).squeeze(-1)


class VisualProbe(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 14, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.encoder(image), prompt), dim=1)).squeeze(-1)


def train_predict(method: str, features: torch.Tensor | None, prompts: torch.Tensor,
                  labels: torch.Tensor, fit_ids: list[int], eval_ids: list[int],
                  args: argparse.Namespace, device: torch.device, fold: int) -> torch.Tensor:
    seed = args.seed + 1000 * args.stage + 10 * fold + MODELS.index(method)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = PromptMLP() if method == "prompt-mlp" else VisualProbe(features.shape[1])
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-2)
    x = None if features is None else features[fit_ids].to(device=device, dtype=torch.float32)
    p = prompts[fit_ids].to(device)
    y = labels[fit_ids].to(device)
    for epoch in range(args.epochs):
        model.train()
        for selection in torch.randperm(len(fit_ids), device=device).split(args.batch_size):
            if x is None:
                logits = model(p[selection])
            else:
                batch = x[selection]
                flip = torch.rand(len(selection), device=device) < 0.5
                if flip.any():
                    batch[flip] = batch[flip].flip(-1)
                logits = model(batch, p[selection])
            loss = F.binary_cross_entropy_with_logits(logits, y[selection])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 8 == 0:
            print(f"    epoch {epoch + 1}/{args.epochs} final-batch BCE={loss.item():.3f}", flush=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(eval_ids), args.batch_size):
            ids = eval_ids[start:start + args.batch_size]
            prompt = prompts[ids].to(device)
            logits = model(prompt) if features is None else model(
                features[ids].to(device=device, dtype=torch.float32), prompt)
            outputs.append(logits.sigmoid().cpu())
    return torch.cat(outputs)


def metrics(records: list[dict]) -> dict:
    truth = [int(r["correct"]) for r in records]
    scores = [float(r["correct_score"]) for r in records]
    groups: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for i, row in enumerate(records):
        groups[(row["object_class"], int(row["target_count"]), row["fold"])].append(i)
    wins = 0.0
    pairs = 0
    eligible_groups = 0
    informative_ids: set[int] = set()
    for indices in groups.values():
        positive = [i for i in indices if truth[i]]
        negative = [i for i in indices if not truth[i]]
        if not positive or not negative:
            continue
        eligible_groups += 1
        informative_ids.update(indices)
        for i in positive:
            for j in negative:
                wins += (scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j])
                pairs += 1
    eps = 1e-6
    return {
        "n": len(records), "correct": sum(truth), "incorrect": len(records) - sum(truth),
        "auroc": auc(truth, scores),
        "within_cell_auroc": wins / pairs if pairs else None,
        "within_cell_pairs": pairs, "within_cell_groups": eligible_groups,
        "within_cell_examples": len(informative_ids),
        "brier": sum((s - y) ** 2 for s, y in zip(scores, truth)) / len(records),
        "log_loss": -sum(y * math.log(max(eps, min(1-eps, s))) +
                         (1-y) * math.log(max(eps, min(1-eps, 1-s)))
                         for s, y in zip(scores, truth)) / len(records),
    }


def main() -> None:
    args = arguments()
    if args.pca_channels != 48 or args.pca_pixels_per_image < 1:
        raise ValueError("This experiment uses exactly 48 PCA channels and positive pixel sampling")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    rows = [row for row in load_rows(args) if row["split"] == "dev"]
    if len(rows) != 432:
        raise ValueError(f"Expected 432 eligible development rows, found {len(rows)}")
    if any(int(r["observed_count"]) not in COUNT_INDEX for r in rows):
        raise ValueError("Observed count outside supported range")
    folds = [[i for i, row in enumerate(rows) if row["fold"] == str(f)] for f in range(5)]
    if not all(folds) or sum(map(len, folds)) != len(rows):
        raise ValueError("Invalid development folds")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.validate_only:
        for row in rows:
            if not feature_path(args.data_root, row).is_file():
                raise FileNotFoundError(feature_path(args.data_root, row))
        print(f"Validated {len(rows)} development feature paths for stage {args.stage}%")
        return
    prompts = prompt_matrix(rows, torch.device("cpu"))
    labels = torch.tensor([float(r["observed_count"] == r["target_count"]) for r in rows])
    raw = load_features(args, rows)
    predictions: dict[str, dict[int, dict]] = {method: {} for method in MODELS}
    for fold, eval_ids in enumerate(folds):
        fit_ids = [i for i in range(len(rows)) if rows[i]["fold"] != str(fold)]
        print(f"Stage {args.stage}%, fold {fold+1}/5: train={len(fit_ids)} validation={len(eval_ids)}", flush=True)
        histogram = baseline_probs(rows, fit_ids, eval_ids, "prompt-hist")
        baseline = torch.tensor([histogram[j, COUNT_INDEX[int(rows[i]["target_count"])]]
                                 for j, i in enumerate(eval_ids)])
        prompt_scores = train_predict("prompt-mlp", None, prompts, labels,
                                      fit_ids, eval_ids, args, device, fold)
        mean, basis, scale = fit_pca(raw, fit_ids, args, device,
                                     args.seed + 100 * args.stage + fold)
        energy = energy_maps(raw, mean, basis, fit_ids, device)
        energy_scores = train_predict("energy+prompt", energy, prompts, labels,
                                      fit_ids, eval_ids, args, device, fold)
        del energy
        signed = project_pca(raw, mean, basis, scale, device)
        signed_scores = train_predict("signed48+prompt", signed, prompts, labels,
                                      fit_ids, eval_ids, args, device, fold)
        del signed
        for method, scores in zip(MODELS, (baseline, prompt_scores, energy_scores, signed_scores)):
            for j, i in enumerate(eval_ids):
                row = rows[i]
                predictions[method][i] = {
                    "id": row["id"], "split": "dev", "fold": row["fold"],
                    "stage": args.stage, "model": method,
                    "object_class": row["object_class"],
                    "target_count": int(row["target_count"]),
                    "observed_count": int(row["observed_count"]),
                    "correct": int(labels[i].item()), "correct_score": float(scores[j]),
                }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    all_predictions = []
    for method in MODELS:
        if len(predictions[method]) != len(rows):
            raise RuntimeError(f"Missing out-of-fold predictions for {method}")
        records = [predictions[method][i] for i in range(len(rows))]
        summary = metrics(records)
        summaries.append({"stage": args.stage, "model": method, "cv": summary})
        all_predictions.extend(records)
        print(f"  {method}: AUC={summary['auroc']:.3f} "
              f"within-cell={summary['within_cell_auroc']:.3f} "
              f"({summary['within_cell_pairs']} pairs) Brier={summary['brier']:.3f}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps({
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device_resolved": str(device), "models": MODELS,
        "development_examples": len(rows), "test_used": False,
    }, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)


if __name__ == "__main__":
    main()
