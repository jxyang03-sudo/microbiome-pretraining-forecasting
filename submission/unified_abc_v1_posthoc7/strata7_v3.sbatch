#!/bin/bash
# Read-only strata with reference forecasts, As15 added; no training: sbatch strata7_v3.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=express
#SBATCH --job-name=strata7v3
#SBATCH --output=benchmarks/unified_abc_v1_posthoc7/logs/strata7_v3_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
# The frozen package checks the accepted environment (threads and these variables), as in the formal jobs.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.unified_abc_v1_posthoc7.test_strata7 submission.unified_abc_v1_posthoc7.test_strata7_v2 submission.unified_abc_v1_posthoc7.test_strata7_v3
srun .venvs/b-global-v1/bin/python -B -m submission.unified_abc_v1_posthoc7.strata7_v3
