#!/bin/bash
# Login-side continuation of the formal downstream stage. Runs on the operator's machine, never on the cluster, never in a job.
#
# Every round (default every 2 hours) runs, on the login node, exactly the command an operator would run by hand:
#   python -m submission.unified_abc_v1_down.submit formal --go
# It submits the units of repeats 1 and 2 whose repeat 0 is complete; parts already in the ledger are skipped.
# The remote command is started with setsid/nohup and writes its exit code to a file, so that a dropped SSH connection
# does not end it while it holds the submission lock.
#
# The loop STOPS, without any retry, `absent` record or removal of a lock, on:
#   - an SSH failure, a timeout, or an answer that is not complete
#   - a previous round that has not ended, a submission lock that is held, a round that runs longer than 30 minutes
#   - a non-zero exit code of the submission
#   - a submission without an answer in the ledger, a task that is invalid, stopped or persistently nonfinite,
#     or a unit that cannot start because its repeat 0 failed (read from the gate)
#   - every unit having its first part in the ledger while a planned later part is missing (needs a check by hand)
# It ENDS normally when every planned part of all 900 units is in the ledger with an answer.
# A stop prints the reason and the last answer; the operator then looks at holder.json, the processes, the ledger and both
# views of the scheduler before anything is resumed.
#
#   continue_formal.sh            the loop
#   continue_formal.sh --check    one round that runs the submission WITHOUT --go (prints only); for testing the stop paths
set -u
HOST=${CONTINUE_HOST:-user@cluster.example.edu}
EVERY=${CONTINUE_EVERY:-7200}
GO="--go"
[ "${1:-}" = "--check" ] && GO=""
SSH=(/c/Windows/System32/OpenSSH/ssh.exe -i "$HOME/.ssh/id_ed25519" -o BatchMode=yes -o ConnectTimeout=60
     -o ServerAliveInterval=60 -o ServerAliveCountMax=3)

remote() {
  # $1: "--go" or empty. Prints STATE/SUBMIT_RC/LOG/LEDGER/GATE lines; the last line is END.
  "${SSH[@]}" "$HOST" "GO='$1' bash -s" <<'REMOTE'
set -u
cd /path/to/microbiome-pretraining-forecasting || { echo "STATE no-project"; echo END; exit 0; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 U1_PACKAGE=unified_abc_v1_frozen
PY=".venvs/b-global-v1/bin/python -B"
R=benchmarks/unified_abc_v1_frozen/runs/formal/submit_down
L=$R/continue_formal
mkdir -p -m 700 "$L"
if [ -e "$L/running" ]; then echo "STATE previous-round-not-ended $(cat "$L/running")"; echo END; exit 0; fi
if [ -e "$R/submitting" ]; then echo "STATE lock-held"; cat "$R/submitting/holder.json" 2>/dev/null | sed 's/^/LOCK /'; echo END; exit 0; fi
stamp=$(date +%Y%m%d_%H%M%S)
echo "$stamp" > "$L/running"
setsid nohup bash -c "$PY -m submission.unified_abc_v1_down.submit formal $GO > '$L/$stamp.log' 2>&1; echo \$? > '$L/$stamp.rc'; rm -f '$L/running'" \
  < /dev/null > /dev/null 2>&1 &
for i in $(seq 180); do [ -e "$L/$stamp.rc" ] && break; sleep 10; done
if [ ! -e "$L/$stamp.rc" ]; then echo "STATE round-still-running $stamp"; echo END; exit 0; fi
echo "SUBMIT_RC $(cat "$L/$stamp.rc") $stamp"
tail -n 5 "$L/$stamp.log" | sed 's/^/LOG /'
$PY - <<'PY' 2>&1 | sed 's/^/LEDGER /'
from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_down import engine, submit as S
book = engine.ledger(C.ROOT, "formal")
plan = S.plan(C.ROOT, "formal")
print("first", sum((u, 1) in book for u in range(900)), "missing", sum((u, p) not in book for u, p, _ in plan),
      "unanswered", sum(r["job"] is None for r in book.values()))
PY
$PY -m submission.unified_abc_v1_down.gate formal 2>&1 | grep -E "^(states|units that|units waiting|submission without|the submission lock|task |NOT COMPLETE|COMPLETE|Traceback|[A-Za-z]*Error)" | sed 's/^/GATE /'
echo END
REMOTE
}

round() {
  local out code
  out=$(remote "$GO")
  code=$?
  date
  echo "$out"
  if [ $code -ne 0 ] || [ "$(echo "$out" | tail -n 1)" != "END" ]; then echo "STOP: SSH failed or the answer is incomplete (exit $code)"; return 2; fi
  if echo "$out" | grep -q "^STATE "; then echo "STOP: $(echo "$out" | grep '^STATE ')"; return 2; fi
  if ! echo "$out" | grep -q "^SUBMIT_RC 0 "; then echo "STOP: the submission did not end with 0"; return 2; fi
  if ! echo "$out" | grep -qE "^LEDGER first [0-9]+ missing [0-9]+ unanswered [0-9]+$"; then echo "STOP: the ledger could not be read"; return 2; fi
  if echo "$out" | grep -qE "^LEDGER .* unanswered [1-9]"; then echo "STOP: a submission without an answer"; return 2; fi
  if echo "$out" | grep -qE "^GATE (task .*\| (INVALID|STOPPED|PERSISTENT NONFINITE)|units that cannot start|the submission lock|submission without|Traceback|[A-Za-z]*Error)"; then
    echo "STOP: the gate reports a state that needs an operator"; return 2
  fi
  if echo "$out" | grep -qE "^LEDGER first 900 missing 0 unanswered 0$"; then echo "DONE: every planned part of all 900 units is in the ledger"; return 0; fi
  if echo "$out" | grep -qE "^LEDGER first 900 missing [1-9]"; then echo "STOP: every unit has its first part, but a planned later part is missing"; return 2; fi
  return 1
}

if [ -z "$GO" ]; then round; echo "check round ended with $?"; exit 0; fi
while :; do
  round
  case $? in
    0) exit 0 ;;
    2) exit 2 ;;
  esac
  sleep "$EVERY"
done
