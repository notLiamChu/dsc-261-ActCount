#!/bin/bash
#SBATCH --job-name=sd35-b20-view
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=sd35-b20-view-%j.out
#SBATCH --error=sd35-b20-view-%j.err

set -euo pipefail
module load pytorch-conda/2.8

script_dir="${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1
data_root="${V3_OUTPUT_ROOT:-/work/hdd/bbjr/${USER}/sd35-numeracy-v3}"
html_path="${V3_VIEWER_HTML:-${script_dir}/block20-cell02-cumulative.html}"

srun "${script_dir}/.venv-sd35/bin/python" "${script_dir}/visualize_block20_v3.py" \
    --manifest "${script_dir}/prompts/numeracy_smoke_v3.csv" \
    --output-root "${data_root}" \
    --cell "${V3_VIEWER_CELL:-2}" \
    --replicate-start "${V3_VIEWER_REPLICATE_START:-0}" \
    --reference-cell-stop 12 \
    --fit-pixels-per-map 128 \
    --html "${html_path}"
