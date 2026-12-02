#!/usr/bin/env bash
set -euo pipefail

# Run from repository root. All inputs must already be on persistent storage.
if [[ $# -ne 4 ]]; then
  echo "Usage: bash scripts/run_retake_paper_a100.sh BANK_JSON MODEL_SNAPSHOT SPEAKER_ONNX RUN_DIR" >&2
  exit 2
fi
bank=$1
model=$2
speaker_model=$3
run=$4
python_bin=${PYTHON:-python}
[[ -r "$bank" && -r "$model/config.json" && -r "$speaker_model" ]]
mkdir "$run"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# The timeout owns the worker process group. The external reservation still has
# to be stopped in Qualia. Never run this command on an unbounded reservation.
watchdog=(timeout --signal=TERM --kill-after=20s 85m)
if [[ ${RETAKE_OUTER_DEADLINE:-0} == 1 ]]; then watchdog=(); fi
if ! "${watchdog[@]}" bash -c '
  set -euo pipefail
  python_bin=$1
  bank=$2
  model=$3
  speaker_model=$4
  run=$5
  speakers=(1089 1284 1995 1580)
  IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
  if (( ${#devices[@]} < ${#speakers[@]} )); then
    echo "This preset needs four visible GPUs." >&2
    exit 2
  fi
  pids=()
  for gpu in "${!speakers[@]}"; do
    speaker=${speakers[$gpu]}
    CUDA_VISIBLE_DEVICES=${devices[$gpu]} "$python_bin" scripts/run_retake_paper.py "$bank" "$run" \
      --engine qwen --model-dir "$model" --speaker-model "$speaker_model" \
      --speakers "$speaker" --max-minutes 80 --batch-size "${RETAKE_BATCH_SIZE:-8}" \
      --reference-diagnostics \
      >"$run/worker-$speaker.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  exit "$failed"
' bash "$python_bin" "$bank" "$model" "$speaker_model" "$run"; then
  echo "At least one lane failed or reached the deadline. Read worker logs in $run." >&2
  exit 1
fi
"$python_bin" scripts/report_retake_paper.py "$run" "$run"
