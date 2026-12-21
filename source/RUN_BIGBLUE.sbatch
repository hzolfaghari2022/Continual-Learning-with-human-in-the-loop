#!/bin/bash
#SBATCH --job-name=Arm26_tracking_v2
#SBATCH --account=mdavoodilab
#SBATCH --partition=agpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:30:00
#SBATCH --output=Arm26_tracking_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONUTF8=1
PYTHON="${ARM26_PYTHON:-$HOME/.conda/envs/arm26-cl/bin/python}"
OUT="${ARM26_OUT:-runs/bigblue_tracking_${SLURM_JOB_ID}}"
BACKUP=()
if [[ "${ARM26_BACKUP:-0}" == "1" ]]; then BACKUP+=(--backup); fi
"$PYTHON" run.py --profile "${ARM26_PROFILE:-pilot}" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}" --device cuda --steps "${ARM26_STEPS:-1200}" --heads 1 --seeds 21 22 23 --mode "${ARM26_ROLLOUT_MODE:-ends}" --controller both --no-browser "${BACKUP[@]}"
