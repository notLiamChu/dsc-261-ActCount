#!/bin/bash
#SBATCH --job-name=sd35-correctness
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-5%3
#SBATCH --output=correctness-%A_%a.out
#SBATCH --error=correctness-%A_%a.err

set -euo pipefail
module load pytorch-conda/2.8
script_dir="${SLURM_SUBMIT_DIR}"
python="${COUNT_VENV:-$HOME/sd35-numeracy-v3/.venv-sd35}/bin/python"
data_root="${COUNT_DATA_ROOT:-/work/hdd/bbjr/${USER}/sd35-numeracy-v3}"
stage=$((SLURM_ARRAY_TASK_ID * 10))
output_dir="${script_dir}/runs/correctness-array-${SLURM_ARRAY_JOB_ID}/stage-${stage}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1

if [[ ! -x "$python" || ! -d "$data_root" ]]; then
    echo "Missing Python environment or data root: $python $data_root" >&2
    exit 1
fi
mkdir -p "$output_dir"
echo "Stage ${stage}% on $(hostname), output $output_dir"
srun "$python" "${script_dir}/run_correctness_probes.py" \
    --data-root "$data_root" \
    --reviews "${script_dir}/sd35-v3-reviews.json" \
    --splits "${script_dir}/splits.csv" \
    --output-dir "$output_dir" \
    --stage "$stage" \
    --device cuda
