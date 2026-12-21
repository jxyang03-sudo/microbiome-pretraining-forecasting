#!/bin/bash
# Read-only mask-rate sensitivity of comparison B with the main-analysis method (P1h05, P1h50); no training: sbatch mask10.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=express
#SBATCH --job-name=mask10
#SBATCH --output=benchmarks/unified_abc_v1_posthoc10/logs/mask10_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
# The frozen package checks the accepted environment (threads and these variables), as in the formal jobs.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.unified_abc_v1_posthoc8.test_bh8 submission.unified_abc_v1_posthoc9.test_b_context submission.unified_abc_v1_posthoc10.test_mask10
srun .venvs/b-global-v1/bin/python -B -m submission.unified_abc_v1_posthoc10.mask10
