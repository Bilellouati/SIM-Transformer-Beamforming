#!/bin/bash
# Option 1 (end-to-end from raw pilot) applied to the dedicated K=1/K=4
# models: bit-depth sweep at L=5, then SIM-layer sweep at 2-bit.
# Waits for the perfect-CSI queue (run_all.sh) to finish first, since
# both share the GPU and must never run in parallel.

cd "$(dirname "$0")"

wait_for_other_queue() {
  while tasklist //FI "IMAGENAME eq python.exe" 2>/dev/null | grep -q python.exe; do
    echo "[WAIT] perfect-CSI queue still running, waiting..."
    sleep 60
  done
}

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
  echo "[QUEUE-OPT1] Starting: $desc"
  echo "=================================================="
  "$@"
  echo "[QUEUE-OPT1] Finished: $desc (exit code $?)"
}

echo "[QUEUE-OPT1] Waiting for perfect-CSI queue to finish..."
wait_for_other_queue
echo "[QUEUE-OPT1] Clear to start."

# ---- Bit-depth sweep, L=5, Option 1 ----
run_job "Option1 K=4 L=5 1-bit" python -u train_dedicated_option1.py --K 4 --L 5 --bits 1
run_job "Option1 K=4 L=5 2-bit" python -u train_dedicated_option1.py --K 4 --L 5 --bits 2
run_job "Option1 K=4 L=5 3-bit" python -u train_dedicated_option1.py --K 4 --L 5 --bits 3
run_job "Option1 K=1 L=5 1-bit" python -u train_dedicated_option1.py --K 1 --L 5 --bits 1
run_job "Option1 K=1 L=5 2-bit" python -u train_dedicated_option1.py --K 1 --L 5 --bits 2
run_job "Option1 K=1 L=5 3-bit" python -u train_dedicated_option1.py --K 1 --L 5 --bits 3

# ---- SIM-layer sweep, 2-bit, Option 1 (L=5 already covered above) ----
run_job "Option1 K=4 L=1 2-bit" python -u train_dedicated_option1.py --K 4 --L 1 --bits 2
run_job "Option1 K=4 L=2 2-bit" python -u train_dedicated_option1.py --K 4 --L 2 --bits 2
run_job "Option1 K=4 L=3 2-bit" python -u train_dedicated_option1.py --K 4 --L 3 --bits 2
run_job "Option1 K=4 L=4 2-bit" python -u train_dedicated_option1.py --K 4 --L 4 --bits 2
run_job "Option1 K=1 L=1 2-bit" python -u train_dedicated_option1.py --K 1 --L 1 --bits 2
run_job "Option1 K=1 L=2 2-bit" python -u train_dedicated_option1.py --K 1 --L 2 --bits 2
run_job "Option1 K=1 L=3 2-bit" python -u train_dedicated_option1.py --K 1 --L 3 --bits 2
run_job "Option1 K=1 L=4 2-bit" python -u train_dedicated_option1.py --K 1 --L 4 --bits 2 --epochs 650 --patience 150

# ---- SIM-layer sweep, 1-bit, Option 1 (L=5 already covered above) ----
run_job "Option1 K=4 L=1 1-bit" python -u train_dedicated_option1.py --K 4 --L 1 --bits 1
run_job "Option1 K=4 L=2 1-bit" python -u train_dedicated_option1.py --K 4 --L 2 --bits 1
run_job "Option1 K=4 L=3 1-bit" python -u train_dedicated_option1.py --K 4 --L 3 --bits 1
run_job "Option1 K=4 L=4 1-bit" python -u train_dedicated_option1.py --K 4 --L 4 --bits 1
run_job "Option1 K=1 L=1 1-bit" python -u train_dedicated_option1.py --K 1 --L 1 --bits 1
run_job "Option1 K=1 L=2 1-bit" python -u train_dedicated_option1.py --K 1 --L 2 --bits 1
run_job "Option1 K=1 L=3 1-bit" python -u train_dedicated_option1.py --K 1 --L 3 --bits 1
run_job "Option1 K=1 L=4 1-bit" python -u train_dedicated_option1.py --K 1 --L 4 --bits 1 --epochs 650 --patience 150

echo "=================================================="
echo "[QUEUE-OPT1] ALL OPTION-1 JOBS COMPLETE"
echo "=================================================="
