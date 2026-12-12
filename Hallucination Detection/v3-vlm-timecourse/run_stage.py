"""Render one Block-20 PCA48-energy stage and count objects with frozen Molmo2."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from timecourse_common import MODEL_ID, PROMPT, STAGES, load_test_rows, parse_count


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_maps(rows: list[dict], args: argparse.Namespace, image_dir: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import load_file

    anchors = np.array([[13, 8, 30], [48, 26, 101], [32, 110, 151],
                        [40, 177, 139], [244, 230, 87]], dtype=np.float32)
    basis = load_file(str(args.input_dir / "basis.pca48.safetensors"), device="cpu")
    device = torch.device("cuda")
    mean = basis["mean"].float().to(device)
    components = basis["components"].float().to(device)
    scale = float(basis["energy_scale_shared"].item())
    if mean.shape != (1536,) or components.shape != (1536, 48) or scale <= 0:
        raise ValueError("Unexpected PCA48 basis")
    image_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        image_path = image_dir / f"{row['id']}.png"
        if image_path.is_file():
            with Image.open(image_path) as image:
                if image.size != (48, 48):
                    raise ValueError(f"Unexpected cached map: {image_path}")
            continue
        feature_path = args.data_root / Path(row["image_path"]).with_suffix(".safetensors")
        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)
        with safe_open(str(feature_path), framework="pt", device="cpu") as handle:
            feature = handle.get_tensor(f"block20_{args.stage:03d}")
        if tuple(feature.shape) != (1536, 48, 48):
            raise ValueError(f"Unexpected Block 20 shape for {row['id']}")
        x = feature.to(device, dtype=torch.float32).permute(1, 2, 0).reshape(-1, 1536)
        scores = (x - mean) @ components
        energy = scores.square().sum(dim=1).clamp_min(0).sqrt().reshape(48, 48)
        t = np.clip(energy.cpu().numpy() / scale, 0, 1)
        position = t * (len(anchors) - 1)
        left = np.minimum(position.astype(np.int32), len(anchors) - 2)
        fraction = (position - left)[..., None]
        colors = anchors[left] * (1 - fraction) + anchors[left + 1] * fraction
        tmp = image_path.with_suffix(".tmp")
        Image.fromarray(np.rint(colors).astype(np.uint8), "RGB").save(tmp, format="PNG")
        os.replace(tmp, image_path)
        if index % 50 == 0:
            print(f"Rendered/checked {index}/{len(rows)} maps", flush=True)
    del mean, components, basis
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/molmo2-timecourse"))
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    rows, reference = load_test_rows(args.input_dir, args.fold)
    print(f"fold={args.fold} stage={args.stage}% test={len(rows)} PCA-reference={sum(r['basis_reference'] for r in rows)} "
          f"correct={sum(r['final_correct'] for r in rows)}", flush=True)
    if args.validate_only:
        return
    if args.data_root is None:
        parser.error("--data-root is required for inference")
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    stage_dir = args.run_dir / f"stage-{args.stage:03d}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    config_path = stage_dir / "run_config.json"
    config = {"stage": args.stage, "fold": args.fold, "model_id": args.model_id, "prompt": PROMPT,
              "reviews_sha256": digest(args.input_dir / "reviews.json"),
              "splits_sha256": digest(args.input_dir / "splits_long.csv"),
              "basis_sha256": digest(args.input_dir / "basis.pca48.safetensors"),
              "render": "48x48 PCA48 L2 energy, fixed scale/ramp; 384x384 bilinear"}
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Incompatible previous stage configuration: {config_path}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    predictions = stage_dir / "predictions.jsonl"
    completed = set()
    if predictions.exists():
        for line in predictions.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record["id"] in completed or record["stage"] != args.stage:
                    raise ValueError(f"Duplicate/mismatched saved prediction: {record}")
                completed.add(record["id"])
    if completed - {r["id"] for r in rows}:
        raise ValueError("Saved predictions contain non-test IDs")
    pending = [r for r in rows if r["id"] not in completed]
    print(f"completed={len(completed)} pending={len(pending)}", flush=True)
    if not pending:
        return
    image_dir = stage_dir / "maps"
    phase_started = time.monotonic()
    print("Starting PCA map rendering/check", flush=True)
    render_maps(pending, args, image_dir)
    print(f"PCA maps ready in {time.monotonic() - phase_started:.1f}s", flush=True)
    phase_started = time.monotonic()
    print("Loading Molmo processor", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    print(f"Molmo processor ready in {time.monotonic() - phase_started:.1f}s", flush=True)
    phase_started = time.monotonic()
    print("Loading Molmo model", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    print(f"Molmo model ready in {time.monotonic() - phase_started:.1f}s", flush=True)
    with predictions.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(pending, 1):
            if index == 1:
                print(f"Starting first prediction: id={row['id']}", flush=True)
            with Image.open(image_dir / f"{row['id']}.png") as source:
                image = source.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
            prompt = PROMPT.format(object_class=row["object_class"].replace("-", " "))
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True).to(model.device)
            started = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=32)
            torch.cuda.synchronize()
            answer = processor.tokenizer.decode(
                output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            record = {"id": row["id"], "stage": args.stage, "answer": answer,
                      "count": parse_count(answer), "seconds": round(time.monotonic()-started, 3)}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if index == 1:
                print(f"First prediction saved in {time.monotonic() - started:.1f}s", flush=True)
            if index % 25 == 0 or index == len(pending):
                print(f"Predicted {index}/{len(pending)} stage {args.stage}%", flush=True)


if __name__ == "__main__":
    main()
