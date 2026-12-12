#!/bin/bash
#SBATCH --job-name=sd35-pretrained-density
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --array=0-4%3
#SBATCH --output=pretrained-%A_%a.out
#SBATCH --error=pretrained-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
python="${PRETRAINED_PYTHON:-$HOME/sd35-numeracy-v3/.venv-sd35/bin/python}"
script_dir="$SLURM_SUBMIT_DIR"
input_dir="${PRETRAINED_INPUT:-$HOME/sd35-v3-density-count/input}"
weights="${PRETRAINED_WEIGHTS:-$HOME/sd35-v3-mobile-count/weights/mobilenet_v3_small_imagenet1k_v1.pth}"
output_dir="${script_dir}/runs/pretrained-array-${SLURM_ARRAY_JOB_ID}/fold-${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
if [[ ! -x "$python" || ! -s "$input_dir/annotations.json" || ! -s "$weights" ]]; then
  echo "Missing Python, input, or MobileNetV3 weights: $python $input_dir $weights" >&2
  exit 1
fi
mkdir -p "$output_dir"
srun "$python" "${script_dir}/run_pretrained_density.py" \
  --input-dir "$input_dir" \
  --weights-file "$weights" \
  --output-dir "$output_dir" \
  --fold "$SLURM_ARRAY_TASK_ID"
