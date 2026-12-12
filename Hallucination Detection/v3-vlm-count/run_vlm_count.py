"""Frozen Molmo2 count reader for 20% Block-20 PCA48 heatmaps.

The VLM sees only the RGB heatmap and object class, never the requested count,
human annotations, final image, or final review. Outputs append per image so an
interrupted shard can resume safely.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path


MODEL_ID = "allenai/Molmo2-4B"
PROMPT = (
    "This is a false-color visualization of a developing image, not a photo. "
    "How many distinct instances of {object_class} are apparent? Ignore background "
    "texture. Reply with one integer only, or UNCERTAIN if they cannot be counted."
)


def load_cards(root: Path, split: str) -> list[dict]:
    prefix = "window.HEATMAP_ANNOTATION_MANIFEST = "
    manifest_text = (root / "manifest.js").read_text(encoding="utf-8-sig")
    if not manifest_text.startswith(prefix):
        raise ValueError("Unexpected manifest format")
    manifest = json.loads(manifest_text[len(prefix):].strip().removesuffix(";"))
    annotations = json.loads((root / "annotations.json").read_text(encoding="utf-8-sig"))[
        "annotations"
    ]
    annotation_by_id = {r["id"]: r for r in annotations}
    with (root / "splits.csv").open(encoding="utf-8-sig", newline="") as file:
        split_by_id = {r["id"]: r for r in csv.DictReader(file)}
    reference = set(manifest["basis_reference_ids"])
    if (len(manifest["cards"]) != 540 or len(annotation_by_id) != 540
            or len(split_by_id) != 600 or len(reference) != 55):
        raise ValueError("Unexpected dataset size or duplicate ID")
    cards = []
    for card in manifest["cards"]:
        sample_id = card["id"]
        annotation = annotation_by_id[sample_id]
        row = split_by_id[sample_id]
        if row["split"] != split or sample_id in reference or annotation["uncountable"]:
            continue
        if (card["stage"] != 20 or annotation["stage"] != 20
                or annotation["object_class"] != card["object_class"]
                or row["object_class"] != card["object_class"]):
            raise ValueError(f"Card/annotation/split mismatch for {sample_id}")
        image = root / card["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        cards.append({"id": sample_id, "class": card["object_class"],
                      "image": image, "fold": row["fold"]})
    cards.sort(key=lambda r: r["id"])
    expected = 384 if split == "dev" else 98
    if len(cards) != expected:
        raise ValueError(f"Expected {expected} eligible {split} maps, found {len(cards)}")
    return cards


def parse_count(answer: str) -> int | None:
    text = answer.strip().lower()
    if "uncertain" in text or "cannot" in text or "can't" in text:
        return None
    digits = [int(value) for value in re.findall(r"\b\d{1,2}\b", text)]
    if len(digits) == 1 and 0 <= digits[0] <= 30:
        return digits[0]
    if not digits:
        words = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12}
        found = [value for word, value in words.items()
                 if re.search(rf"\b{word}\b", text)]
        if len(found) == 1:
            return found[0]
    return None


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="For a smoke run only")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = arguments()
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards or args.limit < 0:
        raise ValueError("Invalid shard or limit")
    all_cards = load_cards(args.input_dir, args.split)
    cards = [card for index, card in enumerate(all_cards)
             if index % args.num_shards == args.shard]
    if args.limit:
        cards = cards[:args.limit]
    print(f"split={args.split} eligible={len(all_cards)} shard={args.shard}/"
          f"{args.num_shards} selected={len(cards)} model={args.model_id}", flush=True)
    if args.validate_only:
        return

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run on a GPU node")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_file = args.output_dir / "run_config.json"
    config = {"model_id": args.model_id, "split": args.split,
              "num_shards": args.num_shards, "shard": args.shard,
              "prompt": PROMPT, "resize": "RGB 48x48 to 384x384 bilinear"}
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Run configuration changed: {config_file}")
    else:
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    output_file = args.output_dir / "predictions.jsonl"
    completed = set()
    if output_file.exists():
        for line in output_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sample_id = json.loads(line)["id"]
                if sample_id in completed:
                    raise ValueError(f"Duplicate saved prediction: {sample_id}")
                completed.add(sample_id)
    pending = [card for card in cards if card["id"] not in completed]
    print(f"completed={len(completed)} pending={len(pending)}", flush=True)
    if not pending:
        return

    print("Loading model and processor", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    with output_file.open("a", encoding="utf-8") as stream:
        for index, card in enumerate(pending, 1):
            with Image.open(card["image"]) as source:
                if source.size != (48, 48):
                    raise ValueError(f"Unexpected heatmap size: {card['image']}")
                image = source.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
            prompt = PROMPT.format(object_class=card["class"].replace("-", " "))
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True,
            ).to(model.device)
            started = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=32)
            torch.cuda.synchronize()
            answer = processor.tokenizer.decode(
                output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True
            ).strip()
            record = {"id": card["id"], "class": card["class"], "fold": card["fold"],
                      "split": args.split, "model_id": args.model_id,
                      "answer": answer, "count": parse_count(answer),
                      "seconds": round(time.monotonic() - started, 3)}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"[{index}/{len(pending)}] {card['id']} -> {answer!r} "
                  f"(count={record['count']})", flush=True)


if __name__ == "__main__":
    main()
