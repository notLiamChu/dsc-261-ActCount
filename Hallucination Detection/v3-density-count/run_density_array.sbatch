#!/bin/bash
#SBATCH --job-name=sd35-point-density
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --array=0-5%3
#SBATCH --output=density-%A_%a.out
#SBATCH --error=density-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
python="${DENSITY_PYTHON:-$HOME/sd35-numeracy-v3/.venv-sd35/bin/python}"
script_dir="$SLURM_SUBMIT_DIR"
run_dir="${script_dir}/runs/density-array-${SLURM_ARRAY_JOB_ID}/task-${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
if [[ ! -x "$python" || ! -s "${script_dir}/input/annotations.json" ]]; then
  echo "Missing Python or packaged input" >&2
  exit 1
fi
mkdir -p "$run_dir"
srun "$python" "${script_dir}/run_density_count.py" \
  --input-dir "${script_dir}/input" \
  --output-dir "$run_dir" \
  --task "$SLURM_ARRAY_TASK_ID"
