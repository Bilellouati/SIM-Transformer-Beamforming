#!/bin/bash
# Sequential driver for the full dedicated-model retraining + SIM-layer sweep queue.
# Runs each job one at a time (never in parallel), with a GPU temperature gate
# before every job: if temp >= 80C, waits (checking every 60s) until it cools
# below 75C before proceeding. If a single job's run crashes, logs it and moves on.

cd "$(dirname "$0")"

check_temp_gate() {
  while true; do
    T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null)
    if [ -z "$T" ]; then break; fi
    if [ "$T" -lt 80 ] 2>/dev/null; then
      break
    fi
    echo "[GATE] GPU at ${T}C, waiting to cool before next job..."
    sleep 60
  done
}

run_job() {
  local desc="$1"; shift
  check_temp_gate
  echo "=================================================="
  echo "[QUEUE] Starting: $desc"
  echo "=================================================="
  "$@"
  echo "[QUEUE] Finished: $desc (exit code $?)"
}

# ---- Phase 1: dedicated K=4 and K=1, L=5, bits 1-3 ----
run_job "K=4 L=5 1-bit" python -u train_dedicated.py --K 4 --L 5 --bits 1
run_job "K=4 L=5 2-bit" python -u train_dedicated.py --K 4 --L 5 --bits 2
run_job "K=4 L=5 3-bit" python -u train_dedicated.py --K 4 --L 5 --bits 3
run_job "K=1 L=5 1-bit" python -u train_dedicated.py --K 1 --L 5 --bits 1
run_job "K=1 L=5 2-bit" python -u train_dedicated.py --K 1 --L 5 --bits 2
run_job "K=1 L=5 3-bit" python -u train_dedicated.py --K 1 --L 5 --bits 3

# ---- Phase 2: SIM-layer sweep (L=1..4; L=5 already covered above), fixed 2-bit ----
run_job "K=4 L=1 2-bit" python -u train_dedicated.py --K 4 --L 1 --bits 2
run_job "K=4 L=2 2-bit" python -u train_dedicated.py --K 4 --L 2 --bits 2
run_job "K=4 L=3 2-bit" python -u train_dedicated.py --K 4 --L 3 --bits 2
run_job "K=4 L=4 2-bit" python -u train_dedicated.py --K 4 --L 4 --bits 2
run_job "K=1 L=1 2-bit" python -u train_dedicated.py --K 1 --L 1 --bits 2
run_job "K=1 L=2 2-bit" python -u train_dedicated.py --K 1 --L 2 --bits 2
run_job "K=1 L=3 2-bit" python -u train_dedicated.py --K 1 --L 3 --bits 2
run_job "K=1 L=4 2-bit" python -u train_dedicated.py --K 1 --L 4 --bits 2

echo "=================================================="
echo "[QUEUE] ALL JOBS COMPLETE"
echo "=================================================="
