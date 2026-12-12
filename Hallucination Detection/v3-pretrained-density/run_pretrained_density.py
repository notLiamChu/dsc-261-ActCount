"""Compare ImageNet-pretrained and random MobileNetV3 spatial density encoders.

Only development folds are evaluated. No prompt fields enter either network.
Both variants use the same architecture, decoder, loss, and training schedule.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from run_density_count import block, load_data, summarize


MODELS = ("imagenet-init", "random-init")
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--weights-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(5), required=True)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


class MobilePointNet(nn.Module):
    """MobileNetV3 stem and first three blocks; skips preserve 48px structure."""

    def __init__(self, state: dict | None):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        if state is not None:
            base.load_state_dict(state, strict=True)
        self.encoder = base.features[:4]
        self.dec12 = block(24 + 16, 32)
        self.dec24 = block(32 + 16, 24)
        self.dec48 = block(24 + 3, 16)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, -7.0)

    def forward(self, x):
        h = x
        skips = []
        for layer in self.encoder:
            h = layer(h)
            skips.append(h)
        a, b, c = skips[0], skips[1], skips[3]
        if a.shape[1:] != (16, 24, 24) or b.shape[1:] != (16, 12, 12) or c.shape[1:] != (24, 6, 6):
            raise ValueError(f"Unexpected MobileNetV3 feature shapes: {[tuple(z.shape) for z in skips]}")
        h = self.dec12(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        h = self.dec24(torch.cat((F.interpolate(h, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        h = self.dec48(torch.cat((F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False), x), 1))
        return F.softplus(self.out(h))


def predict(model, images, ids, batch_size, device):
    model.eval()
    counts, maps = [], []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch = images[ids[start:start + batch_size]].to(device)
            out = model(batch).cpu()
            counts.extend(out.sum((1, 2, 3)).tolist())
            maps.append(out)
    return counts, torch.cat(maps)


def fit(model_name, state, images, target, train, args, device):
    seed = args.seed + args.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MobilePointNet(state if model_name == "imagenet-init" else None).to(device)
    pretrained = model_name == "imagenet-init"
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-5 if pretrained else 3e-4},
        {"params": list(model.dec12.parameters()) + list(model.dec24.parameters()) +
         list(model.dec48.parameters()) + list(model.out.parameters()), "lr": 3e-4},
    ], weight_decay=1e-3)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        count_losses = []
        map_losses = []
        for shuffled in torch.randperm(len(train)).split(args.batch_size):
            take = [train[i] for i in shuffled.tolist()]
            x = images[take].to(device).clone()
            y = target[take].to(device).clone()
            flip = torch.rand(len(take), device=device) < 0.5
            if flip.any():
                x[flip] = x[flip].flip(-1)
                y[flip] = y[flip].flip(-1)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            count_loss = F.smooth_l1_loss(out.sum((1, 2, 3)), y.sum((1, 2, 3)))
            map_loss = (out - y).square().sum() / len(take)
            loss = count_loss + 10.0 * map_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
            count_losses.append(count_loss.item())
            map_losses.append(map_loss.item())
        if epoch + 1 in (1, 5, 10, 20, args.epochs):
            print(f"{model_name} fold={args.fold} epoch={epoch+1} "
                  f"total={np.mean(losses):.4f} count={np.mean(count_losses):.4f} "
                  f"map={np.mean(map_losses):.4f}", flush=True)
    return model


def preview(output_dir, model_name, ids, rows, original, target, predictions):
    output_dir.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(ids[:6]):
        left = Image.fromarray((original[i].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)).resize((288, 288), Image.Resampling.NEAREST)
        truth = target[i, 0].numpy()
        pred = predictions[j, 0].numpy()
        scale = max(float(truth.max()), float(pred.max()), 1e-4)
        middle = Image.fromarray((truth / scale * 255).clip(0, 255).astype(np.uint8)).convert("RGB").resize((288, 288), Image.Resampling.NEAREST)
        right = Image.fromarray((pred / scale * 255).clip(0, 255).astype(np.uint8)).convert("RGB").resize((288, 288), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (864, 312), "white")
        for k, tile in enumerate((left, middle, right)):
            canvas.paste(tile, (k * 288, 24))
        ImageDraw.Draw(canvas).text((4, 4), f"{rows[i]['id']}  image | human points | {model_name} density  predicted={pred.sum():.2f}", fill="black")
        canvas.save(output_dir / f"{model_name}-{rows[i]['id']}.png")


def main():
    args = arguments()
    if args.epochs < 1 or args.batch_size < 1 or not args.weights_file.is_file():
        raise ValueError("Invalid epochs/batch size or missing pretrained weights")
    raw, target, rows, reference = load_data(args.input_dir)
    train = [i for i, r in enumerate(rows) if r["split"] == "dev" and r["fold"] != str(args.fold)]
    evaluate = [i for i, r in enumerate(rows) if r["split"] == "dev" and r["fold"] == str(args.fold) and not r["basis_reference"]]
    if not train or not evaluate or set(train) & set(evaluate):
        raise ValueError("Invalid development fold")
    print(f"fold={args.fold} training={len(train)} validating={len(evaluate)} reference={len(reference)}", flush=True)
    state = torch.load(args.weights_file, map_location="cpu", weights_only=True)
    # Check the file and spatial feature shapes before requesting GPU time.
    with torch.no_grad():
        MobilePointNet(state).eval()(torch.zeros((2, 3, 48, 48)))
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; submit the GPU batch script")
    device = torch.device("cuda")
    images = (raw - IMAGENET_MEAN) / IMAGENET_STD
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    diagnostics = []
    for name in MODELS:
        model = fit(name, state, images, target, train, args, device)
        train_counts, _ = predict(model, images, train, args.batch_size, device)
        val_counts, val_maps = predict(model, images, evaluate, args.batch_size, device)
        train_mae = sum(abs(value - rows[i]["heatmap_count"]) for value, i in zip(train_counts, train)) / len(train)
        val_mae = sum(abs(value - rows[i]["heatmap_count"]) for value, i in zip(val_counts, evaluate)) / len(evaluate)
        print(f"{name} fold={args.fold} train_heatmap_MAE={train_mae:.4f} val_heatmap_MAE={val_mae:.4f}", flush=True)
        diagnostics.append({"model": name, "train_n": len(train), "train_heatmap_mae": train_mae,
                            "train_heatmap_exact": sum(round(v) == rows[i]["heatmap_count"] for v, i in zip(train_counts, train)) / len(train),
                            "val_heatmap_mae": val_mae})
        for i, value in zip(evaluate, val_counts):
            records.append({**rows[i], "task": args.fold, "model": name, "prediction": float(value)})
        preview(args.output_dir / "previews", name, evaluate, rows, raw, target, val_maps)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {"fold": args.fold, "training": len(train), "validation": len(evaluate),
              "diagnostics": diagnostics, "metrics": [summarize(records, name) for name in MODELS]}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for metric in result["metrics"]:
        print(f"{metric['model']}: val_final_exact={metric['final_exact']:.3f} "
              f"val_heatmap_exact={metric['heatmap_exact']:.3f} "
              f"within_cell_auc={metric['within_cell_auc']}", flush=True)


if __name__ == "__main__":
    main()
