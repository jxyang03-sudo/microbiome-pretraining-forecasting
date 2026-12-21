#!/bin/bash
#SBATCH --job-name=hall_score
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --constraint=intel
#SBATCH --no-requeue
#SBATCH --chdir=/path/to/microbiome-pretraining-forecasting
#SBATCH --output=/path/to/microbiome-pretraining-forecasting/benchmarks/paper1_hall_test_v1/jobs_v2/score_%j.out
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
pkg=benchmarks/paper1_hall_test_v1
py=.venvs/b-global-v1/bin/python
(cd "$pkg" && sha256sum -c SHA256SUMS_v2.txt --quiet)
root="$pkg/runs/protocol_v2"
test ! -e "$root/score"
echo "58ceae79763c10b15a98ae9ccc40ca3416137fd584310a464aaa8c2e7c387e10  $root/preflight/done.json" | sha256sum -c -
srun "$py" -B "$pkg/run.py" score --authorized-stage score
"$py" -B - <<'PY'
import hashlib,json,pathlib
d=pathlib.Path('benchmarks/paper1_hall_test_v1/runs/protocol_v2/score')
rec=json.loads((d/'done.json').read_bytes())
raw=(d/'summary.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==rec['files']['summary.json']
obj=json.loads(raw)
assert len(list((d/'private').glob('*.npz')))==2250
assert obj['n_patients']==30 and len(obj['arm_errors'])==50 and len(obj['primary'])==60 and len(obj['reference_contrasts'])==200
print('Complete. Aggregate SHA256',rec['files']['summary.json'])
PY
