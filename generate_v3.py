"""Generate SD3.5 Medium numeracy images and early block-20 features."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
EARLY_PERCENTAGES = (0, 10, 20, 30, 40, 50)
LATENT_PERCENTAGES = EARLY_PERCENTAGES + (100,)
SHARDS = 40  # Ten object classes times four requested counts.


def read_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "prompt", "object_class", "target_count", "replicate", "seed"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing columns: {sorted(required - set(reader.fieldnames or []))}")
        samples = []
        for index, row in enumerate(reader):
            if None in row or any(row.get(field) in (None, "") for field in required):
                raise ValueError(f"Malformed manifest row {index + 2}")
            sample = {
                "id": row["id"],
                "prompt": row["prompt"].strip(),
                "object_class": row["object_class"].strip(),
                "target_count": int(row["target_count"]),
                "replicate": int(row["replicate"]),
                "seed": int(row["seed"]),
            }
            if (sample["id"] != f"{index:04d}" or not sample["prompt"]
                    or not sample["object_class"] or sample["target_count"] not in (3, 4, 5, 6)
                    or sample["replicate"] < 0 or not 0 <= sample["seed"] < 2**63):
                raise ValueError(f"Invalid manifest row {index + 2}: {sample}")
            samples.append(sample)
    if len(samples) != 600 or len({row["seed"] for row in samples}) != 600:
        raise ValueError("Expected exactly 600 samples with unique seeds")
    cells = {(row["object_class"], row["target_count"]) for row in samples}
    if len(cells) != SHARDS:
        raise ValueError(f"Expected {SHARDS} distinct object/count cells, found {len(cells)}")
    for index, sample in enumerate(samples):
        if sample["replicate"] != index // SHARDS:
            raise ValueError(f"Manifest order does not match 40-cell sharding at {sample['id']}")
        if (sample["object_class"], sample["target_count"]) != (
            samples[index % SHARDS]["object_class"], samples[index % SHARDS]["target_count"]
        ):
            raise ValueError(f"Manifest cell order changes at {sample['id']}")
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--block", type=int, default=20)
    parser.add_argument("--feature-size", type=int, default=48)
    parser.add_argument("--limit", type=int, default=600, help="First N manifest rows; used for a pilot")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=SHARDS,
                        help="Parallel worker count; must divide 40")
    parser.add_argument("--replicate-start", type=int, default=0,
                        help="Inclusive replicate index for checkpointed runs")
    parser.add_argument("--replicate-end", type=int, default=15,
                        help="Exclusive replicate index for checkpointed runs")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def expected_settings(sample: dict, args: argparse.Namespace) -> dict:
    return {
        **sample,
        "model_id": MODEL_ID,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "feature_block": args.block,
        "feature_spatial_size": args.feature_size,
        "feature_percentages": list(EARLY_PERCENTAGES),
        "latent_percentages": list(LATENT_PERCENTAGES),
        "latent_dtype": "torch.bfloat16",
    }


def main() -> None:
    args = parse_args()
    if args.steps < 10 or args.steps % 10:
        raise ValueError("--steps must be a multiple of 10")
    if args.guidance_scale <= 1:
        raise ValueError("Guidance scale must exceed 1 to capture the conditional CFG branch")
    if args.feature_size < 4 or not 1 <= args.limit <= 600:
        raise ValueError("Invalid feature size or limit")
    if (args.num_shards < 1 or SHARDS % args.num_shards
            or not 0 <= args.shard_id < args.num_shards):
        raise ValueError("Shard count must divide 40 and shard ID must be in range")
    if not 0 <= args.replicate_start < args.replicate_end <= 15:
        raise ValueError("Replicate range must satisfy 0 <= start < end <= 15")
    samples = read_manifest(args.manifest)
    assigned = [(index, sample) for index, sample in enumerate(samples[:args.limit])
                if index % args.num_shards == args.shard_id
                and args.replicate_start <= sample["replicate"] < args.replicate_end]
    if not assigned:
        print(f"Shard {args.shard_id} has no samples under limit {args.limit}", flush=True)
        return

    import torch
    from diffusers import StableDiffusion3Pipeline
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import save_file
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run inside a Delta GPU allocation")
    print(f"Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}", flush=True)
    pipe = StableDiffusion3Pipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    blocks = pipe.transformer.transformer_blocks
    if not 0 <= args.block < len(blocks):
        raise ValueError(f"Block {args.block} unavailable; model has {len(blocks)} blocks")
    latent_channels = int(pipe.transformer.config.in_channels)
    patch = int(pipe.transformer.config.patch_size)
    latent_height = 1024 // pipe.vae_scale_factor
    latent_width = 1024 // pipe.vae_scale_factor
    latent_shape = (latent_channels, latent_height, latent_width)
    if latent_shape != (16, 128, 128) or latent_height % patch or latent_width % patch:
        raise RuntimeError(f"Unexpected model latent/patch configuration: {latent_shape}, patch={patch}")
    token_height, token_width = latent_height // patch, latent_width // patch
    hook_steps = {percent * args.steps // 100: percent for percent in EARLY_PERCENTAGES}
    latent_steps = {percent * args.steps // 100: percent for percent in LATENT_PERCENTAGES[1:]}
    expected_keys = {f"latent_{percent:03d}" for percent in LATENT_PERCENTAGES}
    expected_keys |= {f"block{args.block:02d}_{percent:03d}" for percent in EARLY_PERCENTAGES}
    for position, (index, sample) in enumerate(assigned, start=1):
        stem = sample["id"]
        cell_dir = args.output_root / f"cell-{index % SHARDS:02d}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        tensor_path = cell_dir / f"{stem}.safetensors"
        png_path = cell_dir / f"{stem}.png"
        metadata_path = cell_dir / f"{stem}.json"
        settings = expected_settings(sample, args)
        if metadata_path.exists():
            old = json.loads(metadata_path.read_text(encoding="utf-8"))
            mismatches = [key for key, value in settings.items() if old.get(key) != value]
            if mismatches and not args.overwrite:
                raise ValueError(f"{stem} settings differ ({', '.join(mismatches)}); use a new output root")
        if not args.overwrite and all(path.is_file() and path.stat().st_size > 0
                                      for path in (tensor_path, png_path, metadata_path)):
            try:
                with Image.open(png_path) as image:
                    image.verify()
                with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
                    valid = set(handle.keys()) == expected_keys
                if valid:
                    print(f"[{position}/{len(assigned)}] skipping {stem}", flush=True)
                    continue
            except (OSError, ValueError):
                pass

        generator = torch.Generator(device="cuda").manual_seed(sample["seed"])
        initial = pipe.prepare_latents(
            batch_size=1,
            num_channels_latents=latent_channels,
            height=1024,
            width=1024,
            dtype=pipe.transformer.dtype,
            device=torch.device("cuda"),
            generator=generator,
        )
        if tuple(initial.shape) != (1, *latent_shape) or initial.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected initial latent: {initial.shape}, {initial.dtype}")
        tensors = {"latent_000": initial[0].detach().cpu().contiguous()}
        snapshots = [{"percent": 0, "completed_steps": 0, "latent_scheduler_timestep": None}]
        feature_timesteps: dict[int, float] = {}
        hook_calls = 0

        def capture_block(_module, _inputs, output):
            nonlocal hook_calls
            step_index = hook_calls
            hook_calls += 1
            if step_index not in hook_steps:
                return
            percent = hook_steps[step_index]
            if not isinstance(output, tuple) or len(output) != 2:
                raise RuntimeError(f"Block output is not a (text, image) tuple at step {step_index}")
            image_tokens = output[1]
            if (image_tokens.ndim != 3 or image_tokens.shape[0] != 2
                    or image_tokens.shape[1] != token_height * token_width):
                raise RuntimeError(f"Unexpected block image-token shape: {tuple(image_tokens.shape)}")
            # Diffusers CFG ordering is [unconditional, conditional]. Keep only
            # the prompt-conditioned branch and preserve the spatial token grid.
            channels = image_tokens.shape[2]
            feature_map = image_tokens[1].transpose(0, 1).reshape(
                1, channels, token_height, token_width
            )
            feature_map = F.interpolate(
                feature_map.float(), size=(args.feature_size, args.feature_size),
                mode="bilinear", align_corners=False,
            )
            tensors[f"block{args.block:02d}_{percent:03d}"] = (
                feature_map[0].to(torch.bfloat16).detach().cpu().contiguous()
            )
            feature_timesteps[percent] = float(pipe.scheduler.timesteps[step_index])

        def record_step(_pipeline, step_index, timestep, callback_kwargs):
            completed = step_index + 1
            if completed in latent_steps:
                percent = latent_steps[completed]
                tensors[f"latent_{percent:03d}"] = (
                    callback_kwargs["latents"][0].detach().cpu().contiguous()
                )
                snapshots.append({
                    "percent": percent,
                    "completed_steps": completed,
                    "latent_scheduler_timestep": float(timestep),
                })
            return callback_kwargs

        hook = blocks[args.block].register_forward_hook(capture_block)
        try:
            with torch.inference_mode():
                image = pipe(
                    prompt=sample["prompt"],
                    height=1024,
                    width=1024,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    latents=initial,
                    generator=generator,
                    callback_on_step_end=record_step,
                    callback_on_step_end_tensor_inputs=["latents"],
                    output_type="pil",
                ).images[0].convert("RGB")
        finally:
            hook.remove()
        if hook_calls != args.steps or set(tensors) != expected_keys:
            raise RuntimeError(f"Incomplete capture for {stem}: calls={hook_calls}, keys={sorted(tensors)}")
        if len(snapshots) != len(LATENT_PERCENTAGES):
            raise RuntimeError(f"Incomplete latent metadata for {stem}")
        for key, value in tensors.items():
            if not torch.isfinite(value.float()).all():
                raise RuntimeError(f"Non-finite values in {key} for {stem}")
        for snapshot in snapshots:
            percent = snapshot["percent"]
            if percent in feature_timesteps:
                snapshot["feature_scheduler_timestep"] = feature_timesteps[percent]

        metadata = {
            **settings,
            "dataset_version": "sd35-numeracy-smoke-v3",
            "manifest_index": index,
            "scheduler": type(pipe.scheduler).__name__,
            "latent_shape_chw": list(latent_shape),
            "latent_representation": "scheduler_state_before_vae_scaling",
            "vae_scaling_factor": float(pipe.vae.config.scaling_factor),
            "vae_shift_factor": float(pipe.vae.config.shift_factor),
            "feature_keys": [f"block{args.block:02d}_{p:03d}" for p in EARLY_PERCENTAGES],
            "feature_shape_chw": list(tensors[f"block{args.block:02d}_000"].shape),
            "feature_representation": "conditional CFG image tokens after transformer block; bilinear resized; no PCA",
            "feature_step_semantics": "block feature before denoising step at given percent completed",
            "snapshots": snapshots,
            "image_shape_hwc": [image.height, image.width, 3],
            "software": {"torch": torch.__version__, "diffusers": __import__("diffusers").__version__},
        }
        tensor_tmp = cell_dir / f"{stem}.partial.safetensors"
        png_tmp = cell_dir / f"{stem}.partial.png"
        metadata_tmp = cell_dir / f"{stem}.partial.json"
        save_file(tensors, str(tensor_tmp))
        image.save(png_tmp, format="PNG")
        metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(tensor_tmp, tensor_path)
        os.replace(png_tmp, png_path)
        os.replace(metadata_tmp, metadata_path)
        print(f"[{position}/{len(assigned)}] saved {stem}: {sample['prompt']}", flush=True)


if __name__ == "__main__":
    main()
