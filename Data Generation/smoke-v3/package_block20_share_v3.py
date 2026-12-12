"""Package one five-image cell batch, raw tensors, and its HTML viewer."""

from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import tarfile

from generate_v3 import EARLY_PERCENTAGES, MODEL_ID, SHARDS, read_manifest


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, BytesIO(data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--html", type=Path, default=Path("block20-cell02-cumulative.html"))
    parser.add_argument("--archive", type=Path, default=Path("sd35-block20-cell02-share.tar.gz"))
    parser.add_argument("--cell", type=int, default=2)
    parser.add_argument("--replicate-start", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.cell < SHARDS or not 0 <= args.replicate_start <= 10:
        parser.error("cell must be 0-39 and replicate-start must be 0-10")
    if not args.html.is_file():
        raise FileNotFoundError(args.html)
    basis_path = args.html.with_suffix(".pca48.safetensors")
    basis_meta_path = args.html.with_suffix(".pca48.json")
    if not basis_path.is_file() or not basis_meta_path.is_file():
        raise FileNotFoundError("PCA48 basis files are missing beside the HTML viewer")
    samples = read_manifest(args.manifest)
    selected = [samples[args.cell + SHARDS * rep]
                for rep in range(args.replicate_start, args.replicate_start + 5)]
    folder = args.output_root / f"cell-{args.cell:02d}"
    files: list[tuple[Path, str]] = [
        (args.html, "viewer.html"),
        (basis_path, "pca48.safetensors"),
        (basis_meta_path, "pca48.json"),
    ]
    for sample in selected:
        stem = sample["id"]
        for suffix in (".png", ".json", ".safetensors"):
            source = folder / f"{stem}{suffix}"
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty packet component: {source}")
            files.append((source, f"cell-{args.cell:02d}/{stem}{suffix}"))
        meta = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
        if (meta.get("id") != stem or meta.get("seed") != sample["seed"]
                or meta.get("model_id") != MODEL_ID or meta.get("feature_block") != 20
                or meta.get("feature_percentages") != list(EARLY_PERCENTAGES)):
            raise ValueError(f"Metadata mismatch in {stem}.json")

    root = f"sd35-block20-cell{args.cell:02d}-reps{args.replicate_start:02d}-{args.replicate_start + 4:02d}"
    description = f"""# SD3.5 Medium Block 20 PCA batch

Five generations for `{selected[0]['object_class']}`, target count {selected[0]['target_count']},
replicates {args.replicate_start}-{args.replicate_start + 4}. IDs: {', '.join(s['id'] for s in selected)}.

Open `viewer.html` in a browser. It embeds 512-pixel final-image previews and Block 20
PCA maps at {', '.join(str(p) + '%' for p in EARLY_PERCENTAGES)}. A 48-component
PCA basis is fitted to separate reference images at 0%, 10%, and 20% only, then
frozen before projecting these five examples. The browser shows per-pixel cumulative
PCA energy through PCs 1-3, 1-6, ..., 1-48, alongside cumulative reference variance.
The shared-scale colors are comparable across stages and cutoffs. The per-cutoff
scale is useful for inspecting weaker structure but changes color scaling.
This exploratory reference set is small and is not the final training-split PCA basis.
`pca48.safetensors` contains the frozen mean, 48 component vectors, and map scales;
`pca48.json` lists the reference sample IDs and fit parameters.

`cell-{args.cell:02d}/` contains full 1024×1024 PNGs, per-image JSON metadata, and
raw `.safetensors` packets with Block 20 maps and scheduler latents. The first
denoiser call is labeled 0%; it is not a decoded initial-noise image. The final
PNG is needed to annotate numerical correctness; no correctness labels are supplied.

`manifest_subset.csv` holds prompt, object class, requested count, replicate, and
unique seed for the five included images. `SHA256SUMS.txt` lists hashes for the
files copied into this archive.
"""
    manifest_stream = StringIO(newline="")
    fields = ("id", "prompt", "object_class", "target_count", "replicate", "seed")
    writer = csv.DictWriter(manifest_stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)
    checksums = []
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, mode="w:gz", compresslevel=3) as archive:
        add_bytes(archive, f"{root}/README.md", description.encode("utf-8"))
        add_bytes(archive, f"{root}/manifest_subset.csv", manifest_stream.getvalue().encode("utf-8"))
        for source, relative in files:
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            checksums.append(f"{digest.hexdigest()}  {relative}\n")
            archive.add(source, arcname=f"{root}/{relative}", recursive=False)
        add_bytes(archive, f"{root}/SHA256SUMS.txt", "".join(checksums).encode("ascii"))
    print(f"Wrote {args.archive}: {len(selected)} images, {len(files)} files, "
          f"{args.archive.stat().st_size / 2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
