#!/bin/bash
# Read-only paired intervals for all four pretrained arms (paired6 plus single-visit As15); no training: sbatch run6b.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=express
#SBATCH --job-name=posthoc6b
#SBATCH --chdir=/path/to/microbiome-pretraining-forecasting
#SBATCH --output=/path/to/microbiome-pretraining-forecasting/benchmarks/unified_abc_v1_posthoc6b/logs/run6b_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
# The frozen package checks the accepted environment (threads and these variables), as in the formal jobs.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.unified_abc_v1_posthoc6.test_paired6 submission.unified_abc_v1_posthoc6b.test_paired6b
srun .venvs/b-global-v1/bin/python -B -m submission.unified_abc_v1_posthoc6b.paired6b
