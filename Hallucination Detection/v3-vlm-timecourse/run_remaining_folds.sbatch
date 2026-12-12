#!/bin/bash
#SBATCH --job-name=sd35-molmo-folds
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-23%3
#SBATCH --output=molmo-folds-%A_%a.out
#SBATCH --error=molmo-folds-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="$SLURM_SUBMIT_DIR"
python="${VLM_PYTHON:-$HOME/sd35-v3-vlm-count/.venv-vlm/bin/python}"
data_root="${V3_DATA_ROOT:-/work/hdd/bbjr/$USER/sd35-numeracy-v3}"
fold=$((1 + SLURM_ARRAY_TASK_ID / 6))
stage=$(((SLURM_ARRAY_TASK_ID % 6) * 10))
run_dir="$script_dir/runs/molmo2-timecourse-fold-$fold"
export HF_HOME="${HF_HOME:-/work/hdd/bbjr/$USER/hf-cache}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -f "$data_root/cell-00/0000.safetensors" ]]; then
  echo "Missing Python or v3 feature data: $python $data_root" >&2
  exit 1
fi
mkdir -p "$HF_HOME"
echo "task=$SLURM_ARRAY_TASK_ID fold=$fold stage=$stage%"
srun "$python" "$script_dir/run_stage.py" \
  --input-dir "$script_dir" --data-root "$data_root" \
  --run-dir "$run_dir" --fold "$fold" --stage "$stage"
