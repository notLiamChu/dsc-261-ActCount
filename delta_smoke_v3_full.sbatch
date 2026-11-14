#!/bin/bash
#SBATCH --job-name=sd35-v3-full
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-119%3
#SBATCH --output=sd35-v3-full-%A_%a.out
#SBATCH --error=sd35-v3-full-%A_%a.err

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

cell=$((SLURM_ARRAY_TASK_ID % 40))
checkpoint=$((SLURM_ARRAY_TASK_ID / 40))
replicate_start=$((checkpoint * 5))
replicate_end=$((replicate_start + 5))
mkdir -p "${HF_HUB_CACHE}" "${output_root}"
echo "Cell ${cell}, checkpoint ${checkpoint}: replicates ${replicate_start}-${replicate_end} (exclusive end)"

srun "${venv_dir}/bin/python" "${script_dir}/generate_v3.py" \
    --manifest "${manifest}" \
    --output-root "${output_root}" \
    --steps 40 \
    --guidance-scale 4.5 \
    --block 20 \
    --feature-size 48 \
    --limit 600 \
    --shard-id "${cell}" \
    --num-shards 40 \
    --replicate-start "${replicate_start}" \
    --replicate-end "${replicate_end}"
