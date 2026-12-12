"""Apply conservative, blinded visual counts to the 20% annotation manifest.

Counts below were read from the Block 20 PCA48 heatmaps and class names only.
The script does not read the final images, target counts, or outcome reviews.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from shutil import copyfile


HERE = Path(__file__).resolve().parent
VIEWER = HERE / "heatmap-20-full"
MANIFEST = VIEWER / "manifest.js"
BACKUP = VIEWER / "manifest-before-assistant.js"
EXPORT = HERE / "assistant-first-pass-20.json"

RAW = {
    "apple": """
0000=3 0001=4 0002=4 0040=3 0043=4 0080=3 0082=4 0083=4
0120=3 0121=4 0122=6 0123=6 0161=2 0162=4 0200=3 0202=4
0203=5 0240=3 0243=6 0280=3 0282=4 0320=3 0321=4 0322=4
0361=4 0363=5 0400=3 0401=4 0402=6 0403=5 0440=3 0442=3
0443=6 0481=4 0482=3 0483=6 0520=3 0522=4 0560=3 0561=4
0562=4 0563=5
""",
    "backpack": """
0020=3 0021=4 0022=4 0060=3 0061=3 0062=5 0063=6 0100=3
0101=3 0103=6 0140=3 0141=3 0142=4 0180=3 0181=3 0182=6
0183=6 0221=4 0222=6 0223=5 0261=4 0262=4 0263=5 0303=6
0341=4 0342=3 0343=4 0380=3 0381=4 0382=6 0383=6 0422=6
0423=6 0462=6 0501=6 0502=5 0503=5 0543=6 0580=3 0582=6
0583=5
""",
    "bottle": """
0008=3 0009=4 0010=3 0011=5 0048=3 0051=5 0088=1 0089=4
0090=4 0091=6 0128=3 0129=4 0130=5 0168=3 0169=4 0171=6
0208=3 0209=3 0210=5 0211=4 0248=3 0249=4 0251=5 0288=3
0289=4 0290=5 0328=3 0330=5 0368=3 0369=4 0370=4 0408=3
0409=4 0410=5 0448=3 0450=5 0451=4 0488=3 0489=4 0490=5
0491=5 0529=4 0531=5 0569=4 0570=4 0571=5
""",
    "cat": """
0028=3 0029=4 0030=3 0068=3 0070=3 0108=2 0109=4 0148=3
0149=3 0150=4 0151=3 0188=3 0190=3 0228=3 0229=4 0230=4
0231=4 0268=3 0271=5 0311=4 0348=2 0349=4 0350=4 0388=3
0391=4 0428=3 0429=4 0430=4 0431=3 0468=3 0470=5 0471=4
0508=3 0509=4 0548=2 0549=3 0550=4 0551=5 0589=3 0590=5
0591=4
""",
    "chair": """
0016=3 0017=2 0018=3 0019=6 0056=3 0058=5 0096=3 0097=4
0098=5 0136=3 0137=4 0138=3 0139=4 0176=3 0177=4 0179=3
0216=3 0217=4 0218=5 0256=3 0257=4 0258=4 0296=3 0297=4
0336=3 0337=4 0338=5 0376=3 0377=4 0379=5 0416=3 0417=4
0456=3 0457=4 0458=4 0459=5 0496=3 0497=4 0536=3 0537=4
0538=3 0539=3 0576=3 0577=4 0578=4 0579=5
""",
    "cup": """
0004=3 0005=4 0006=5 0045=4 0047=3 0086=5 0087=6 0205=4
0247=4 0286=5 0324=3 0366=4 0367=6 0406=6 0407=6 0445=4
0446=6 0525=4 0566=4
""",
    "dog": """
0032=2 0033=4 0034=5 0035=6 0072=3 0112=3 0113=4 0114=4
0115=5 0152=3 0155=6 0192=3 0193=4 0232=3 0233=4 0234=4
0235=6 0272=3 0273=3 0274=3 0275=5 0314=4 0315=4 0352=3
0353=4 0354=3 0355=6 0392=3 0393=4 0394=4 0395=5 0432=3
0433=4 0434=3 0435=5 0472=3 0473=3 0474=4 0513=3 0514=3
0515=4 0552=3 0553=4 0555=5 0592=3 0593=4 0594=4 0595=5
""",
    "toy car": """
0036=3 0037=3 0038=6 0039=4 0077=4 0078=4 0079=5 0116=3
0117=2 0118=4 0119=4 0157=3 0158=4 0197=4 0198=4 0237=4
0277=4 0279=3 0316=2 0318=4 0357=4 0396=3 0398=3 0437=3
0438=5 0439=4 0476=3 0477=4 0479=4 0516=2 0517=4 0518=4
0559=6 0599=5
""",
    "umbrella": """
0024=3 0027=5 0064=3 0065=4 0067=4 0105=3 0144=3 0145=4
0146=4 0147=5 0186=5 0187=5 0227=6 0264=3 0265=3 0266=6
0267=6 0304=4 0305=4 0306=6 0307=5 0344=3 0345=4 0346=3
0384=3 0385=2 0386=3 0387=5 0424=3 0425=3 0426=6 0464=3
0465=2 0466=4 0467=6 0505=4 0506=5 0507=5 0544=3 0547=6
0585=4 0586=5 0587=6
""",
}


def main() -> None:
    source = MANIFEST.read_text(encoding="utf-8")
    manifest = json.loads(source.partition("=")[2].strip().rstrip(";"))
    cards = {c["id"]: c for c in manifest["cards"]}
    if len(cards) != 600 or any(c["stage"] != 20 for c in cards.values()):
        raise ValueError("Expected 600 unique stage-20 cards")
    existing = manifest.get("default_annotations", {})
    annotations = []
    seen = set()
    for object_class, listing in RAW.items():
        for item in listing.split():
            sample_id, count_text = item.split("=")
            if sample_id in seen or sample_id not in cards:
                raise ValueError(f"Duplicate or unknown sample ID: {sample_id}")
            seen.add(sample_id)
            if cards[sample_id]["object_class"] != object_class:
                raise ValueError(f"Wrong class for {sample_id}")
            key = f"{sample_id}:20"
            if key in existing:
                raise ValueError(f"Would overwrite an existing annotation: {key}")
            count = int(count_text)
            if not 0 <= count <= 9:
                raise ValueError(f"Invalid viewer count: {key}={count}")
            result = {
                "id": sample_id,
                "stage": 20,
                "object_class": object_class,
                "apparent_count": count,
                "confidence": "high",
                "points": [],
                "uncountable": False,
            }
            annotations.append(result)
            existing[key] = {k: result[k] for k in ("apparent_count", "confidence", "points", "uncountable")}

    if BACKUP.exists():
        raise FileExistsError(f"Refusing to overwrite original manifest backup: {BACKUP}")
    copyfile(MANIFEST, BACKUP)
    EXPORT.write_text(
        json.dumps({"schema": "sd35-block20-pca48-blind-v1", "annotations": annotations}, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest["default_annotations"] = existing
    MANIFEST.write_text(
        "window.HEATMAP_ANNOTATION_MANIFEST = " + json.dumps(manifest, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    counts = Counter(a["object_class"] for a in annotations)
    print(f"Added {len(annotations)} blinded high-confidence counts; {len(existing)}/600 done")
    print(dict(sorted(counts.items())))
    print(f"Saved {EXPORT} and original manifest backup {BACKUP}")


if __name__ == "__main__":
    main()
