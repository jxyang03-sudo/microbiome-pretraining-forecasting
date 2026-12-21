#!/bin/bash
#SBATCH --job-name=hall_screen
#SBATCH --partition=express
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --constraint=intel
#SBATCH --no-requeue
#SBATCH --chdir=/path/to/microbiome-pretraining-forecasting
#SBATCH --output=/path/to/microbiome-pretraining-forecasting/benchmarks/paper1_hall_test_v1/jobs_v2/screen_%j.out
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
pkg=benchmarks/paper1_hall_test_v1
py=.venvs/b-global-v1/bin/python
(cd "$pkg" && sha256sum -c SHA256SUMS_v2.txt --quiet)
srun "$py" -B "$pkg/run.py" dates --authorized-stage dates
"$py" -B - <<'PY'
import json
r=json.load(open("benchmarks/paper1_hall_test_v1/runs/protocol_v2/dates/flow.json"))
print(r)
if r["eligible"]==0: raise SystemExit("Zero eligible participants")
PY
srun "$py" -B "$pkg/run.py" identity --authorized-stage identity
cat "$pkg/runs/protocol_v2/identity/screen.json"
