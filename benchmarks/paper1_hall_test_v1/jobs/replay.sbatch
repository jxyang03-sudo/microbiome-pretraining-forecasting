#!/bin/bash
#SBATCH --job-name=hall_replay
#SBATCH --partition=express
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:40:00
#SBATCH --constraint=intel
#SBATCH --no-requeue
#SBATCH --chdir=/path/to/microbiome-pretraining-forecasting
#SBATCH --output=/path/to/microbiome-pretraining-forecasting/benchmarks/paper1_hall_test_v1/jobs_v2/replay_%j.out
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
pkg=benchmarks/paper1_hall_test_v1
py=.venvs/b-global-v1/bin/python
(cd "$pkg" && sha256sum -c SHA256SUMS_v2.txt --quiet)
srun "$py" -B "$pkg/run.py" preflight --authorized-stage preflight --lme-archive absent --ridge-archive absent
"$py" -B - <<'PY'
import json,pathlib
d=pathlib.Path("benchmarks/paper1_hall_test_v1/runs/protocol_v2/preflight")
index=json.loads((d/"inventory.json").read_bytes())
print(len(index["weights"]),index["hmp2_replays"])
print(json.loads((d/"references.json").read_bytes()))
PY
