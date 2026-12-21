#!/bin/bash
# Read-only comparison C of the frozen design with the main-analysis method; no training: sbatch c_frozen.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=express
#SBATCH --job-name=cfroz11
#SBATCH --output=benchmarks/unified_abc_v1_posthoc11/logs/c_frozen_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
# The frozen package checks the accepted environment (threads and these variables), as in the formal jobs.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.unified_abc_v1_posthoc8.test_bh8 submission.unified_abc_v1_posthoc9.test_b_context submission.unified_abc_v1_posthoc11.test_c_frozen
srun .venvs/b-global-v1/bin/python -B -m submission.unified_abc_v1_posthoc11.c_frozen
