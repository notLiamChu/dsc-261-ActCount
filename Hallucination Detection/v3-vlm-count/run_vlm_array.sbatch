#!/bin/bash
#SBATCH --job-name=sd35-molmo2-count
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-3%2
#SBATCH --output=molmo2-%A_%a.out
#SBATCH --error=molmo2-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="$SLURM_SUBMIT_DIR"
python="${VLM_PYTHON:-$script_dir/.venv-vlm/bin/python}"
input_dir="${VLM_INPUT:-$HOME/sd35-v3-density-count/input}"
split="${VLM_SPLIT:-dev}"
if [[ "$split" != "dev" && "$split" != "test" ]]; then
  echo "VLM_SPLIT must be dev or test: $split" >&2
  exit 1
fi
run_dir="${VLM_RUN_DIR:-$script_dir/runs/molmo2-$split}"
limit="${VLM_LIMIT:-0}"
num_shards="${VLM_NUM_SHARDS:-4}"
export HF_HOME="${HF_HOME:-/work/hdd/bbjr/$USER/hf-cache}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -s "$input_dir/manifest.js" ]]; then
  echo "Missing VLM Python or density-probe input: $python $input_dir" >&2
  exit 1
fi
mkdir -p "$HF_HOME" "$run_dir/shard-$SLURM_ARRAY_TASK_ID"
srun "$python" "$script_dir/run_vlm_count.py" \
  --input-dir "$input_dir" \
  --output-dir "$run_dir/shard-$SLURM_ARRAY_TASK_ID" \
  --split "$split" --num-shards "$num_shards" --shard "$SLURM_ARRAY_TASK_ID" --limit "$limit"
