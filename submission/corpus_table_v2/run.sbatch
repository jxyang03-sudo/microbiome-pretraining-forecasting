#!/bin/bash
# Aggregate counts of the pretraining corpora (samples before same-day merging, participant characteristics); read-only, no training: sbatch run.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=express
#SBATCH --job-name=corpus_table_v2
#SBATCH --output=benchmarks/corpus_table_v2/logs/run_%j.out
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd /path/to/microbiome-pretraining-forecasting
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
.venvs/b-global-v1/bin/python -B -m unittest submission.corpus_table_v2.test_corpus_table_v2
srun .venvs/b-global-v1/bin/python -B -m submission.corpus_table_v2.corpus_table_v2
