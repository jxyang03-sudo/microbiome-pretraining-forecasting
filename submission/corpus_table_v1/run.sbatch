#!/bin/bash
# Aggregate counts for Supplementary Table S14 and the feature panels; read-only, no training: sbatch run.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --partition=express
#SBATCH --job-name=corpus_table
#SBATCH --output=benchmarks/corpus_table_v1/logs/run_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.corpus_table_v1.test_corpus_table
srun .venvs/b-global-v1/bin/python -B -m submission.corpus_table_v1.corpus_table
