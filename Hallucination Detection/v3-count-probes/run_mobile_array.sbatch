#!/bin/bash
#SBATCH --job-name=sd35-mobile-count
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%3
#SBATCH --output=mobile-%A_%a.out
#SBATCH --error=mobile-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="${SLURM_SUBMIT_DIR}"
python="${COUNT_VENV:-$HOME/sd35-numeracy-v3/.venv-sd35}/bin/python"
data_root="${COUNT_DATA_ROOT:-/work/hdd/bbjr/${USER}/sd35-numeracy-v3}"
weights="${MOBILE_WEIGHTS:-${script_dir}/weights/mobilenet_v3_small_imagenet1k_v1.pth}"
stage=$((SLURM_ARRAY_TASK_ID * 10))
output_dir="${script_dir}/runs/mobile-array-${SLURM_ARRAY_JOB_ID}/stage-${stage}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -d "$data_root" || ! -s "$weights" ]]; then
    echo "Missing Python, data root or pretrained weights: $python $data_root $weights" >&2
    exit 1
fi
mkdir -p "$output_dir"
echo "Stage ${stage}% on $(hostname), output $output_dir"
srun "$python" "${script_dir}/run_mobile_count.py" \
    --data-root "$data_root" \
    --reviews "${script_dir}/sd35-v3-reviews.json" \
    --splits "${script_dir}/splits.csv" \
    --weights-file "$weights" \
    --output-dir "$output_dir" \
    --stage "$stage" \
    --device cuda
