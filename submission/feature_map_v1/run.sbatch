#!/bin/bash
# Mapping of input taxa to model features from the frozen feature spaces (internal aggregates); read-only, no training.
# Before submitting (from any directory):
#   mkdir -p -m 700 /path/to/microbiome-pretraining-forecasting/benchmarks/feature_map_v1/logs
#   check the SHA-256 of feature_map_v1.py, test_feature_map_v1.py and run.sbatch against the reviewed values
#   sbatch /path/to/microbiome-pretraining-forecasting/submission/feature_map_v1/run.sbatch
# Accept the run only if the exit code is 0, result/ holds both files, they parse and their counts agree; a failed run
# leaves a .staging_<pid> directory, which is kept for inspection and never deleted or overwritten automatically.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=express
#SBATCH --job-name=feature_map_v1
#SBATCH --chdir=/path/to/microbiome-pretraining-forecasting
#SBATCH --output=/path/to/microbiome-pretraining-forecasting/benchmarks/feature_map_v1/logs/run_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.feature_map_v1.test_feature_map_v1
srun .venvs/b-global-v1/bin/python -B -m submission.feature_map_v1.feature_map_v1
