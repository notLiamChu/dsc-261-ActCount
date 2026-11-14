#!/bin/bash
#SBATCH --job-name=sd35-numeracy-v3
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --array=0-39%2
#SBATCH --output=sd35-v3-%A_%a.out
#SBATCH --error=sd35-v3-%A_%a.err

set -euo pipefail

module load pytorch-conda/2.8

script_dir="${SLURM_SUBMIT_DIR}"
venv_dir="${V3_VENV:-${script_dir}/.venv-sd35}"
manifest="${script_dir}/prompts/numeracy_smoke_v3.csv"
output_root="${V3_OUTPUT_ROOT:-/work/hdd/bbjr/${USER}/sd35-numeracy-v3}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/work/hdd/bbjr/${USER}/hf-cache/hub}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1

if [[ ! -f "${script_dir}/generate_v3.py" || ! -f "${manifest}" ]]; then
    echo "Submit from the unpacked smoke-v3 directory." >&2
    exit 1
fi
if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing Python environment: ${venv_dir}" >&2
    exit 1
fi
mkdir -p "${HF_HUB_CACHE}" "${output_root}"

srun "${venv_dir}/bin/python" "${script_dir}/generate_v3.py" \
    --manifest "${manifest}" \
    --output-root "${output_root}" \
    --steps 40 \
    --guidance-scale 4.5 \
    --block "${V3_BLOCK:-20}" \
    --feature-size 48 \
    --limit "${V3_LIMIT:-600}" \
    --shard-id "${SLURM_ARRAY_TASK_ID}" \
    --num-shards "${V3_NUM_SHARDS:-40}"
