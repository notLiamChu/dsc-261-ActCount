"""Build a reference-fitted PCA48 viewer for five SD3.5 Block-20 trajectories."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from generate_v3 import EARLY_PERCENTAGES, MODEL_ID, SHARDS, read_manifest


HTML = Path(__file__).with_name("block20_viewer_template.html").read_text(encoding="utf-8")


def png_uri(image: Image.Image) -> str:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def rgb_map(scores: np.ndarray, low: np.ndarray, high: np.ndarray) -> Image.Image:
    span = np.maximum(high - low, 1e-6)
    colors = np.clip((scores - low) / span, 0, 1)
    return Image.fromarray(np.rint(colors * 255).astype(np.uint8), "RGB")


def energy_map(values: np.ndarray, scale: float) -> Image.Image:
    """Render nonnegative PCA score norm with a fixed, monotone color ramp."""
    t = np.clip(values / max(scale, 1e-6), 0, 1)
    anchors = np.array([
        [13, 8, 30], [48, 26, 101], [32, 110, 151],
        [40, 177, 139], [244, 230, 87],
    ], dtype=np.float32)
    position = t * (len(anchors) - 1)
    left = np.minimum(position.astype(np.int32), len(anchors) - 2)
    fraction = (position - left)[..., None]
    colors = anchors[left] * (1 - fraction) + anchors[left + 1] * fraction
    return Image.fromarray(np.rint(colors).astype(np.uint8), "RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--html", type=Path, default=Path("block20-cell02-cumulative.html"))
    parser.add_argument("--cell", type=int, default=2, help="Object/count cell, 0-39")
    parser.add_argument("--replicate-start", type=int, default=0)
    parser.add_argument("--reference-cell-stop", type=int, default=12,
                        help="Use completed cells 0..N-1, excluding the displayed cell")
    parser.add_argument("--fit-pixels-per-map", type=int, default=128)
    args = parser.parse_args()
    if not 0 <= args.cell < SHARDS or not 0 <= args.replicate_start <= 10:
        parser.error("cell must be 0-39 and replicate-start must be 0-10")
    if not 2 <= args.reference_cell_stop <= SHARDS:
        parser.error("reference-cell-stop must be 2-40")
    if not 16 <= args.fit_pixels_per_map <= 2304:
        parser.error("fit-pixels-per-map must be 16-2304")

    samples = read_manifest(args.manifest)
    indices = [args.cell + SHARDS * rep for rep in range(args.replicate_start, args.replicate_start + 5)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    maps: list[torch.Tensor] = []
    rows = []
    for index in indices:
        sample = samples[index]
        cell_dir = args.output_root / f"cell-{args.cell:02d}"
        tensor_path = cell_dir / f"{sample['id']}.safetensors"
        metadata_path = cell_dir / f"{sample['id']}.json"
        final_path = cell_dir / f"{sample['id']}.png"
        if any(not p.is_file() for p in (tensor_path, metadata_path, final_path)):
            raise FileNotFoundError(f"Incomplete packet for {sample['id']} in {cell_dir}")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (meta.get("id") != sample["id"] or meta.get("seed") != sample["seed"]
                or meta.get("model_id") != MODEL_ID or meta.get("feature_block") != 20
                or meta.get("feature_percentages") != list(EARLY_PERCENTAGES)):
            raise ValueError(f"Metadata mismatch for {sample['id']}")
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            for percent in EARLY_PERCENTAGES:
                key = f"block20_{percent:03d}"
                tensor = handle.get_tensor(key)
                if tensor.ndim != 3 or tensor.shape[1:] != (48, 48):
                    raise ValueError(f"Unexpected {key} shape in {tensor_path}: {tuple(tensor.shape)}")
                maps.append(tensor.float().to(device))
        with Image.open(final_path) as im:
            final = im.convert("RGB")
            final.thumbnail((512, 512), Image.Resampling.LANCZOS)
            final_uri = png_uri(final)
        rows.append({"id": sample["id"], "seed": sample["seed"], "final": final_uri, "maps": {}})
        print(f"Loaded {sample['id']}: {sample['prompt']}", flush=True)

    channels = maps[0].shape[0]
    if any(m.shape != (channels, 48, 48) for m in maps):
        raise ValueError("Block feature channel counts differ across samples")
    reference_cells = [cell for cell in range(args.reference_cell_stop) if cell != args.cell]
    if not reference_cells:
        raise ValueError("No independent reference cells available")
    reference_ids = []
    fit_parts = []
    for cell in reference_cells:
        for replicate in range(5):
            sample = samples[cell + SHARDS * replicate]
            reference_ids.append(sample["id"])
            tensor_path = args.output_root / f"cell-{cell:02d}" / f"{sample['id']}.safetensors"
            if not tensor_path.is_file():
                raise FileNotFoundError(f"Reference packet missing: {tensor_path}")
            with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
                for percent in (0, 10, 20):
                    feature = handle.get_tensor(f"block20_{percent:03d}").float().to(device)
                    if feature.shape != (channels, 48, 48):
                        raise ValueError(f"Reference feature shape mismatch in {tensor_path}")
                    pixels = feature.reshape(channels, -1).T
                    selection = torch.randperm(pixels.shape[0], device=device)[:args.fit_pixels_per_map]
                    fit_parts.append(pixels[selection])
    if set(reference_ids) & {row["id"] for row in rows}:
        raise RuntimeError("PCA reference and displayed sample IDs overlap")
    fit = torch.cat(fit_parts, dim=0)
    mean = fit.mean(dim=0)
    print(f"Fitting PCA48 from {len(reference_ids)} independent images: "
          f"{fit.shape[0]} pixels × {channels} channels on {device}", flush=True)
    _, singular_values, components = torch.pca_lowrank(fit, q=56, center=True, niter=3)
    components = components[:, :48]
    for axis in range(48):
        anchor = components[:, axis].abs().argmax()
        if components[anchor, axis] < 0:
            components[:, axis] *= -1
    total_variance = ((fit - mean) ** 2).sum()
    cumulative_variance = (singular_values[:48] ** 2).cumsum(0) / total_variance
    explained3 = float(cumulative_variance[2])
    explained48 = float(cumulative_variance[47])
    reference_scores = ((fit - mean) @ components).cpu().numpy()
    reference_energy = np.sqrt(np.cumsum(reference_scores ** 2, axis=1))
    shared_energy_scale = float(np.quantile(reference_energy[:, 47], 0.99))
    cutoff_values = range(3, 49, 3)
    cutoff_energy_scales = {
        k: float(np.quantile(reference_energy[:, k - 1], 0.99)) for k in cutoff_values
    }
    projected = []
    for feature in maps:
        scores = ((feature.reshape(channels, -1).T - mean) @ components).reshape(48, 48, 48)
        projected.append(scores.cpu().numpy())
    low = np.quantile(reference_scores, 0.01, axis=0)
    high = np.quantile(reference_scores, 0.99, axis=0)
    for row_index, row in enumerate(rows):
        for stage_index, percent in enumerate(EARLY_PERCENTAGES):
            scores = projected[row_index * len(EARLY_PERCENTAGES) + stage_index]
            energy = np.sqrt(np.cumsum(scores ** 2, axis=2))
            row["maps"][str(percent)] = {}
            row["maps"][str(percent)]["rgb"] = png_uri(
                rgb_map(scores[..., :3], low[:3], high[:3]))
            for k in cutoff_values:
                row["maps"][str(percent)][f"energy_{k}"] = png_uri(
                    energy_map(energy[..., k - 1], shared_energy_scale))
                row["maps"][str(percent)][f"energy_local_{k}"] = png_uri(
                    energy_map(energy[..., k - 1], cutoff_energy_scales[k]))

    first = samples[indices[0]]
    data = {
        "model": MODEL_ID,
        "object_class": first["object_class"],
        "target_count": first["target_count"],
        "stages": list(EARLY_PERCENTAGES),
        "reference_count": len(reference_ids),
        "reference_ids": reference_ids,
        "pca_fit_pixels_per_map": args.fit_pixels_per_map,
        "variance3": round(explained3 * 100, 1),
        "variance48": round(explained48 * 100, 1),
        "cumulative_variance": [round(float(cumulative_variance[k - 1]) * 100, 1)
                                for k in cutoff_values],
        "rows": rows,
    }
    args.html.parent.mkdir(parents=True, exist_ok=True)
    basis_path = args.html.with_suffix(".pca48.safetensors")
    basis_meta_path = args.html.with_suffix(".pca48.json")
    save_file({
        "mean": mean.detach().cpu().contiguous(),
        "components": components.detach().cpu().contiguous(),
        "rgb_low": torch.from_numpy(low.astype(np.float32)),
        "rgb_high": torch.from_numpy(high.astype(np.float32)),
        "energy_scale_shared": torch.tensor([shared_energy_scale], dtype=torch.float32),
        "energy_scales_per_cutoff": torch.tensor(
            [cutoff_energy_scales[k] for k in cutoff_values], dtype=torch.float32),
    }, str(basis_path))
    basis_meta_path.write_text(json.dumps({
        "model_id": MODEL_ID,
        "feature_block": 20,
        "feature_percentages": list(EARLY_PERCENTAGES),
        "components_kept": 48,
        "reference_ids": reference_ids,
        "fit_pixels_per_map": args.fit_pixels_per_map,
        "fit_percentages": [0, 10, 20],
        "random_seed": 42,
        "explained_variance_first_3": explained3,
        "explained_variance_first_48": explained48,
        "cumulative_explained_variance": {
            str(k): float(cumulative_variance[k - 1]) for k in cutoff_values
        },
        "energy_map": "sqrt(sum of squared PCA scores for components 1..k) at each pixel",
        "energy_scale_shared": shared_energy_scale,
        "energy_scales_per_cutoff": {str(k): cutoff_energy_scales[k] for k in cutoff_values},
        "projection": "(C-channel feature pixel - mean) @ components",
    }, indent=2) + "\n", encoding="utf-8")
    args.html.write_text(HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    print(f"Wrote {args.html} ({args.html.stat().st_size / 2**20:.1f} MiB) "
          f"and {basis_path}", flush=True)


if __name__ == "__main__":
    main()
