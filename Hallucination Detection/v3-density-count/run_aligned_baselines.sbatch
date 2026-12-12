#!/bin/bash
#SBATCH --job-name=sd35-aligned-cnn
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --array=0-4%3
#SBATCH --output=aligned-cnn-%A_%a.out
#SBATCH --error=aligned-cnn-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="$SLURM_SUBMIT_DIR"
python="${DENSITY_PYTHON:-$HOME/sd35-numeracy-v3/.venv-sd35/bin/python}"
run_dir="$script_dir/runs/aligned-array-${SLURM_ARRAY_JOB_ID}/fold-${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -s "$script_dir/input/annotations.json" ||
      ! -s "$script_dir/splits_long.csv" ]]; then
  echo "Missing Python, heatmap annotations, or teammate splits" >&2
  exit 1
fi
mkdir -p "$run_dir"
srun "$python" "$script_dir/run_aligned_baseline.py" \
  --input-dir "$script_dir/input" --splits-long "$script_dir/splits_long.csv" \
  --output-dir "$run_dir" --fold "$SLURM_ARRAY_TASK_ID"
