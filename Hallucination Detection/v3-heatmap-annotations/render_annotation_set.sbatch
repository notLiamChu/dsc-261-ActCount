#!/bin/bash
#SBATCH --job-name=sd35-b20-annot
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=heatmap-annot-%j.out
#SBATCH --error=heatmap-annot-%j.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="${SLURM_SUBMIT_DIR}"
python="${COUNT_VENV:-$HOME/sd35-numeracy-v3/.venv-sd35}/bin/python"
data_root="${COUNT_DATA_ROOT:-/work/hdd/bbjr/${USER}/sd35-numeracy-v3}"
output_dir="${script_dir}/runs/heatmap-annotation-80"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -d "$data_root" ]]; then
    echo "Missing Python or data root: $python $data_root" >&2
    exit 1
fi
srun "$python" "${script_dir}/build_annotation_set.py" \
    --reviews "${script_dir}/sd35-v3-reviews.json" \
    --splits "${script_dir}/splits.csv" \
    --basis "${script_dir}/basis.pca48.safetensors" \
    --basis-meta "${script_dir}/basis.pca48.json" \
    --data-root "$data_root" \
    --output-dir "$output_dir" \
    --device cuda

tar -czf "${script_dir}/sd35-b20-annotation-80.tar.gz" -C "${script_dir}/runs" heatmap-annotation-80
echo "Packaged ${script_dir}/sd35-b20-annotation-80.tar.gz"
