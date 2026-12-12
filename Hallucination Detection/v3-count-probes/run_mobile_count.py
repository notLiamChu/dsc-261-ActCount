"""Prompt-blind visible-count probes from SD3.5 Block 20 PCA maps.

Only the visual network sees Block 20 data. Requested count and object class
are used after count prediction for scoring, never in the network input.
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
from torchvision.models import mobilenet_v3_small

from run_count_probes import feature_path, fit_pca, load_features, load_rows, metrics, project_pca
from run_heatmap_count import COUNT_INDEX, COUNT_VALUES, energy_maps


STAGES = (0, 10, 20, 30, 40, 50)
METHODS = ("energy-frozen", "energy-tuned", "signed3-frozen", "signed3-tuned")
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--weights-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--pca-channels", type=int, default=48)
    parser.add_argument("--pca-pixels-per-image", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--frozen-epochs", type=int, default=20)
    parser.add_argument("--tuned-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def build_model(weights: dict[str, torch.Tensor], device: torch.device) -> nn.Module:
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(weights, strict=True)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(COUNT_VALUES))
    return model.to(device)


def image_view(raw: torch.Tensor, kind: str, size: int) -> torch.Tensor:
    """Fixed visual encoding; fold-specific PCA scaling was done upstream."""
    if kind == "energy":
        image = (raw.float().clamp(-4, 4) + 4) / 8
    elif kind == "signed3":
        image = (torch.tanh(raw[:, :3].float() / 3) + 1) / 2
    else:
        raise ValueError(kind)
    image = F.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)
    return ((image - IMAGENET_MEAN) / IMAGENET_STD).contiguous()


def frozen_predict(images: torch.Tensor, labels: torch.Tensor, fit_ids: list[int],
                   eval_ids: list[int], weights: dict[str, torch.Tensor],
                   args: argparse.Namespace, device: torch.device, seed: int) -> torch.Tensor:
    seed_all(seed, device)
    model = build_model(weights, device)
    model.features.eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size].to(device)
            z = model.avgpool(model.features(batch)).flatten(1)
            embeddings.append(z.cpu())
    embeddings = torch.cat(embeddings).to(device)
    head = model.classifier
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=0.05)
    y = labels[fit_ids].to(device)
    for epoch in range(args.frozen_epochs):
        head.train()
        for selection in torch.randperm(len(fit_ids), device=device).split(args.batch_size):
            logits = head(embeddings[fit_ids][selection])
            loss = F.cross_entropy(logits, y[selection])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 5 == 0:
            print(f"    frozen epoch {epoch+1}/{args.frozen_epochs} final-batch CE={loss.item():.3f}", flush=True)
    head.eval()
    with torch.no_grad():
        return head(embeddings[eval_ids]).softmax(dim=1).cpu()


def tuned_predict(images: torch.Tensor, labels: torch.Tensor, fit_ids: list[int],
                  eval_ids: list[int], weights: dict[str, torch.Tensor],
                  args: argparse.Namespace, device: torch.device, seed: int) -> torch.Tensor:
    seed_all(seed, device)
    model = build_model(weights, device)
    model.features.requires_grad_(False)
    model.features[-3:].requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": model.features[-3:].parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=0.05)
    y = labels[fit_ids].to(device)
    for epoch in range(args.tuned_epochs):
        model.train()
        model.features[:-3].eval()  # Keep frozen ImageNet BatchNorm statistics fixed.
        for selection in torch.randperm(len(fit_ids), device=device).split(args.batch_size):
            ids = [fit_ids[j] for j in selection.cpu().tolist()]
            batch = images[ids].to(device)
            flip = torch.rand(len(ids), device=device) < 0.5
            if flip.any():
                batch[flip] = batch[flip].flip(-1)
            logits = model(batch)
            loss = F.cross_entropy(logits, y[selection])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 4 == 0:
            print(f"    tuned epoch {epoch+1}/{args.tuned_epochs} final-batch CE={loss.item():.3f}", flush=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(eval_ids), args.batch_size):
            batch = images[eval_ids[start:start + args.batch_size]].to(device)
            outputs.append(model(batch).softmax(dim=1).cpu())
    return torch.cat(outputs)


def prediction_row(row: dict, probabilities: torch.Tensor, method: str, stage: int) -> dict:
    target = int(row["target_count"])
    return {
        "id": row["id"], "split": "dev", "fold": row["fold"],
        "stage": stage, "model": method, "object_class": row["object_class"],
        "target_count": target, "observed_count": int(row["observed_count"]),
        "count_prediction": float((probabilities * torch.tensor(COUNT_VALUES)).sum()),
        "count_rounded": COUNT_VALUES[int(probabilities.argmax())],
        "correct_score": float(probabilities[COUNT_INDEX[target]]),
    }


def main() -> None:
    args = arguments()
    if args.pca_channels != 48 or args.pca_pixels_per_image < 1:
        raise ValueError("The experiment requires 48 PCA channels and positive pixel sampling")
    if args.image_size < 96 or min(args.frozen_epochs, args.tuned_epochs, args.batch_size) < 1:
        raise ValueError("Invalid image size, epochs, or batch size")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if not args.weights_file.is_file():
        raise FileNotFoundError(f"Prepare the pretrained weights first: {args.weights_file}")
    weights = torch.load(args.weights_file, map_location="cpu", weights_only=True)
    _ = build_model(weights, torch.device("cpu"))  # Check exact architecture and weights.
    del _
    rows = [r for r in load_rows(args) if r["split"] == "dev"]
    if len(rows) != 432 or any(int(r["observed_count"]) not in COUNT_INDEX for r in rows):
        raise ValueError("Unexpected development labels")
    folds = [[i for i, row in enumerate(rows) if row["fold"] == str(f)] for f in range(5)]
    if not all(folds) or sum(map(len, folds)) != len(rows):
        raise ValueError("Invalid development folds")
    if args.validate_only:
        for row in rows:
            if not feature_path(args.data_root, row).is_file():
                raise FileNotFoundError(feature_path(args.data_root, row))
        print(f"Validated {len(rows)} development tensors, weights and folds at stage {args.stage}%")
        return
    raw = load_features(args, rows)
    by_method: dict[str, dict[int, dict]] = {method: {} for method in METHODS}
    for fold, eval_ids in enumerate(folds):
        fit_ids = [i for i in range(len(rows)) if rows[i]["fold"] != str(fold)]
        labels = torch.tensor([COUNT_INDEX[int(row["observed_count"])] for row in rows],
                              dtype=torch.long)
        print(f"Stage {args.stage}%, fold {fold+1}/5: train={len(fit_ids)} validation={len(eval_ids)}", flush=True)
        mean, basis, scale = fit_pca(raw, fit_ids, args, device,
                                     args.seed + 100 * args.stage + fold)
        for kind in ("energy", "signed3"):
            representation = (energy_maps(raw, mean, basis, fit_ids, device)
                              if kind == "energy" else project_pca(raw, mean, basis, scale, device))
            images = image_view(representation, kind, args.image_size)
            del representation
            seed = args.seed + 1000 * args.stage + 10 * fold + (0 if kind == "energy" else 1)
            print(f"  training {kind}-frozen", flush=True)
            frozen = frozen_predict(images, labels, fit_ids, eval_ids, weights, args, device, seed)
            print(f"  training {kind}-tuned", flush=True)
            tuned = tuned_predict(images, labels, fit_ids, eval_ids, weights, args, device, seed)
            for method, scores in ((f"{kind}-frozen", frozen), (f"{kind}-tuned", tuned)):
                for j, i in enumerate(eval_ids):
                    by_method[method][i] = prediction_row(rows[i], scores[j], method, args.stage)
            del images
    summaries = []
    predictions = []
    for method in METHODS:
        if len(by_method[method]) != len(rows):
            raise RuntimeError(f"Missing out-of-fold predictions for {method}")
        records = [by_method[method][i] for i in range(len(rows))]
        m = metrics(records)
        summaries.append({"stage": args.stage, "model": method, "cv": m})
        predictions.extend(records)
        print(f"  {method}: count exact={m['count_exact']:.3f} MAE={m['count_mae']:.3f} "
              f"correctness AUC={m['correctness_auroc']:.3f} "
              f"within-cell={m['within_cell_auroc']:.3f} ({m['within_cell_pairs']} pairs)", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps({
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "models": METHODS, "device_resolved": str(device),
        "network_input": "Block 20 PCA maps only; no prompt/class/requested count",
        "test_used": False, "development_examples": len(rows),
    }, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


if __name__ == "__main__":
    main()
