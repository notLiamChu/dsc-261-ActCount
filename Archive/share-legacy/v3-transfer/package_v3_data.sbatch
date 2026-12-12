#!/bin/bash
#SBATCH --job-name=sd35-v3-package
#SBATCH --partition=gpuA100x4
#SBATCH --account=bbjr-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=sd35-v3-package-%j.out
#SBATCH --error=sd35-v3-package-%j.err

set -euo pipefail

module load pytorch-conda/2.8

source_dir="${HOME}/sd35-numeracy-v3"
data_root="/work/hdd/bbjr/${USER}/sd35-numeracy-v3"
package_dir="/work/hdd/bbjr/${USER}/sd35-numeracy-v3-share"

if [[ ! -x "${source_dir}/.venv-sd35/bin/python" ]]; then
  echo "Missing v3 Python environment in ${source_dir}" >&2
  exit 1
fi
if [[ ! -f "${source_dir}/prompts/numeracy_smoke_v3.csv" ]]; then
  echo "Missing v3 manifest" >&2
  exit 1
fi

cd "${source_dir}"
"${source_dir}/.venv-sd35/bin/python" verify_v3.py --output-root "${data_root}"

mkdir -p "${package_dir}"
cat > "${package_dir}/README.txt" <<'EOF'
SD3.5 Medium numeracy v3: 600 generations

Ten class archives contain 60 samples each: counts 3-6, 15 seeds per count.
Each archive has four cell-NN directories with PNG, JSON, and safetensors
packets, the complete prompts/numeracy_smoke_v3.csv manifest, and a blank
reviews/<class>.csv annotation sheet.
Extract all ten archives into the same directory to restore the full dataset.
Verify the downloaded archives with SHA256SUMS before extraction.
Source code: https://github.com/notLiamChu/sd35-numeracy-data-generation
EOF

classes=(apple cup bottle book chair backpack umbrella cat dog toy-car)
mkdir -p "${package_dir}/reviews"
"${source_dir}/.venv-sd35/bin/python" - "${source_dir}/prompts/numeracy_smoke_v3.csv" "${package_dir}/reviews" <<'PY'
import csv
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
review_dir = Path(sys.argv[2])
names = {"toy car": "toy-car"}
fields = ("id", "image_path", "object_class", "target_count", "replicate", "seed",
          "observed_count", "annotation_status", "notes")
with manifest.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 600:
    raise SystemExit(f"Expected 600 manifest rows, found {len(rows)}")
if len({row["object_class"] for row in rows}) != 10:
    raise SystemExit("Expected 10 object classes in the manifest")
for object_class in sorted({row["object_class"] for row in rows}):
    class_rows = [row for row in rows if row["object_class"] == object_class]
    if len(class_rows) != 60:
        raise SystemExit(f"Expected 60 rows for {object_class}, found {len(class_rows)}")
    name = names.get(object_class, object_class)
    path = review_dir / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in class_rows:
            cell = int(row["id"]) % 40
            writer.writerow({
                "id": row["id"],
                "image_path": f"cell-{cell:02d}/{row['id']}.png",
                "object_class": object_class,
                "target_count": row["target_count"],
                "replicate": row["replicate"],
                "seed": row["seed"],
                "observed_count": "",
                "annotation_status": "",
                "notes": "",
            })
PY

for class_index in "${!classes[@]}"; do
  first_cell=$((class_index * 4))
  archive="${package_dir}/sd35-v3-${classes[class_index]}.tar.gz"
  temporary="${archive}.part"
  if [[ -s "${archive}" ]]; then
    echo "Already present: ${archive}"
    gzip -t "${archive}"
    continue
  fi
  rm -f -- "${temporary}"
  cells=()
  for offset in 0 1 2 3; do
    printf -v cell 'cell-%02d' "$((first_cell + offset))"
    cells+=("${cell}")
  done
  echo "Packing ${classes[class_index]}: ${cells[*]}"
  tar -C "${data_root}" -I 'gzip -1' -cf "${temporary}" \
    "${cells[@]}" \
    -C "${source_dir}" prompts/numeracy_smoke_v3.csv \
    -C "${package_dir}" README.txt "reviews/${classes[class_index]}.csv"
  gzip -t "${temporary}"
  mv -- "${temporary}" "${archive}"
done

cd "${package_dir}"
sha256sum -- *.tar.gz > SHA256SUMS
du -h -- *.tar.gz
echo "Created ten verified archives in ${package_dir}"
