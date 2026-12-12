"""Create diagnostic sheets of heatmap annotations beside final images."""

from __future__ import annotations

import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "sd35-block20-pca48-annotations.json"
REVIEWS = Path(__file__).with_name("sd35-v3-reviews.json")
MAPS = Path(__file__).with_name("heatmap-annotation-80") / "images"
FINALS = ROOT / "Shares" / "v3-annotation" / "images"
OUTPUT = Path(__file__).with_name("review_sheets")
FONT = ImageFont.truetype("arial.ttf", 17)
TITLE_FONT = ImageFont.truetype("arial.ttf", 21)


def sheet(items: list[dict], truth: dict, filename: str) -> None:
    width, row_height = 900, 330
    canvas = Image.new("RGB", (width, row_height * len(items)), "#e5edf5")
    draw = ImageDraw.Draw(canvas)
    for j, row in enumerate(items):
        y = j * row_height
        t = truth[row["id"]]
        map_image = Image.open(MAPS / f"{row['id']}-{row['stage']:03d}.png").convert("RGB").resize((288, 288))
        map_draw = ImageDraw.Draw(map_image)
        for px, py in row["points"]:
            cx, cy = (px + 0.5) * 6, (py + 0.5) * 6
            map_draw.ellipse((cx-6, cy-6, cx+6, cy+6), fill="white", outline="red", width=2)
        final_image = Image.open(FINALS / t["image_path"]).convert("RGB").resize((288, 288))
        canvas.paste(map_image, (12, y + 31))
        canvas.paste(final_image, (312, y + 31))
        draw.text((12, y + 3), "48-PC map", font=FONT, fill="black")
        draw.text((312, y + 3), "Final image", font=FONT, fill="black")
        info = [f"{row['id']} | {row['object_class']}", f"Stage {row['stage']}%",
                f"Heatmap: {row['apparent_count'] if not row['uncountable'] else 'uncountable'}",
                f"Final review: {t['observed_count']}", f"Target: {t['target_count']}",
                f"Confidence: {row['confidence']}"]
        for k, line in enumerate(info):
            draw.text((615, y + 36 + 36 * k), line, font=TITLE_FONT if k == 0 else FONT, fill="black")
    OUTPUT.mkdir(exist_ok=True)
    canvas.save(OUTPUT / filename)


def main() -> None:
    data = json.loads(EXPORT.read_text(encoding="utf-8"))
    truth = {r["id"]: r for r in json.loads(REVIEWS.read_text(encoding="utf-8"))}
    done = [r for r in data["annotations"] if r["uncountable"] or isinstance(r["apparent_count"], int)]
    errors = [r for r in done if not r["uncountable"] and r["apparent_count"] != truth[r["id"]]["observed_count"]]
    unsure = [r for r in done if r["uncountable"]]
    agreements = [r for r in done if not r["uncountable"] and r["apparent_count"] == truth[r["id"]]["observed_count"]]
    random.Random(42).shuffle(agreements)
    sampled = []
    for stage in (0, 10, 20, 30, 40, 50):
        sampled += [r for r in agreements if r["stage"] == stage][:2]
    for name, rows in (("errors", errors), ("uncountable", unsure), ("agreements", sampled)):
        for start in range(0, len(rows), 4):
            sheet(rows[start:start+4], truth, f"{name}-{start//4+1}.png")
    print(f"Wrote {len(errors)} errors, {len(unsure)} uncountable, {len(sampled)} sampled agreements to {OUTPUT}")


if __name__ == "__main__":
    main()
