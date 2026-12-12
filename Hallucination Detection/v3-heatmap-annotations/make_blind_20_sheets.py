"""Create contact sheets from 20% heatmaps without loading final images or labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("viewer", type=Path, nargs="?", default=Path("heatmap-20-full"))
    parser.add_argument("--output", type=Path, default=Path("review_20_sheets"))
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()

    source = (args.viewer / "manifest.js").read_text(encoding="utf-8")
    manifest = json.loads(source.partition("=")[2].strip().rstrip(";"))
    annotated = {}
    if args.annotations:
        data = json.loads(args.annotations.read_text(encoding="utf-8"))
        annotated = {row["id"]: row["apparent_count"] for row in data["annotations"]}
    groups = defaultdict(list)
    for card in manifest["cards"]:
        if card["stage"] != 20:
            raise ValueError("Only 20% cards expected")
        groups[card["object_class"]].append(card)

    args.output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for object_class, cards in sorted(groups.items()):
        cards.sort(key=lambda c: c["id"])
        slug = object_class.replace(" ", "-")
        for page, start in enumerate(range(0, len(cards), 20), 1):
            sheet = Image.new("RGB", (5 * 208, 4 * 230), "#101724")
            draw = ImageDraw.Draw(sheet)
            for offset, card in enumerate(cards[start : start + 20]):
                x, y = (offset % 5) * 208, (offset // 5) * 230
                path = args.viewer / card["image"]
                with Image.open(path) as image:
                    if image.size != (48, 48):
                        raise ValueError(f"Unexpected map size: {path}")
                    sheet.paste(image.resize((192, 192), Image.Resampling.BILINEAR), (x + 8, y + 8))
                if card["id"] in annotated:
                    draw.rectangle((x + 9, y + 9, x + 43, y + 31), fill="#081523")
                    draw.text((x + 18, y + 13), str(annotated[card["id"]]), font=font, fill="#ffffff")
                draw.text((x + 9, y + 205), f"{card['id']}  {object_class}", font=font, fill="white")
            output = args.output / f"{slug}-{page}.png"
            sheet.save(output)
            print(output)


if __name__ == "__main__":
    main()
