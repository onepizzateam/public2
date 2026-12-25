#!/usr/bin/env bash
set -euo pipefail
root=${RETAKE_ROOT:?Set RETAKE_ROOT to the persistent workspace directory}
export HF_HOME="${HF_HOME:-$root/huggingface}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PATH="$root/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$root/cpu-build"
worker="$CARGO_TARGET_DIR/release/audionow-moss-worker"

if ! command -v uv >/dev/null; then
  curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$root/bin" sh
fi
if [[ ! -x "$root/cpu-env/bin/python" ]]; then
  uv venv --python 3.12 "$root/cpu-env"
fi
py="$root/cpu-env/bin/python"
if [[ -n "${RETAKE_WORKER:-}" ]]; then
  worker=$RETAKE_WORKER
  [[ -x "$worker" ]]
else
  if ! command -v cargo >/dev/null; then
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
  fi
  if ! command -v cc >/dev/null || ! pkg-config --exists openssl; then
    if [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null; then
      apt-get update -qq
      apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev
    elif [[ -z "${OPENSSL_LIB_DIR:-}" ]]; then
      echo 'Install build-essential pkg-config libssl-dev or set RETAKE_WORKER to a compiled worker.' >&2
      exit 1
    fi
  fi
  cargo build --locked --release --manifest-path engine/Cargo.toml &
  build_pid=$!
fi
uv pip install --python "$py" -r scripts/retake-pilot-requirements.txt
if [[ ! -f "$root/eres2net.onnx" ]]; then
  curl -fsSL --retry 3 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx -o "$root/eres2net.part"
  mv "$root/eres2net.part" "$root/eres2net.onnx"
fi
"$py" scripts/stage_cpu.py "$root"
if [[ -n "${build_pid:-}" ]]; then wait "$build_pid"; fi
if [[ ${1:-} == --stage-only ]]; then
  echo "CPU assets ready in $root"
  exit 0
fi
export HF_HUB_OFFLINE=1
run="$root/results/moss-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
echo "CPU results: $run"
benchmark_outputs() {
  if [[ ${RETAKE_BENCHMARK:-0} == 1 ]]; then
    "$py" scripts/benchmark_voice.py "$run" "$root" "$@"
    "$py" scripts/benchmark_completion.py "$run" "$root/zipformer-small.tar.bz2" "$@"
    "$py" scripts/report_voice.py "$run"
    cat "$run/voice-audit.md"
  fi
}
if [[ ${1:-} == --crossed ]]; then
  uv pip install --python "$py" cmudict==1.1.3
  "$py" scripts/arctic_bank.py "$run"
  "$py" scripts/arctic_render.py "$run" "$worker" "$root/models" evidence/acquisition/model.json
  "$py" scripts/arctic_score.py "$run" "$root"
  "$py" scripts/arctic_robustness.py "$run"
  cat "$run/scores.md"
  cat "$run/robustness.md"
  exit 0
fi
if [[ ${1:-} == --holdout || ${1:-} == --acquire ]]; then
  archive="$root/test-clean.tar.gz"
  if [[ ! -f "$archive" ]]; then
    curl -fsSL --retry 3 https://www.openslr.org/resources/12/test-clean.tar.gz -o "$archive.part"
    mv "$archive.part" "$archive"
  fi
  if [[ $1 == --acquire ]]; then
    uv pip install --python "$py" cmudict==1.1.3
    render_args=("$run" "$worker" "$root/models" "$root/eres2net.onnx" "$archive")
    "$py" scripts/request_render.py "${render_args[@]}" probe
    "$py" scripts/request_fit.py freeze "$run" evidence/acquisition/model.json
    "$py" scripts/request_active.py "$run" evidence/acquisition/contexts.json
    "$py" scripts/request_render.py "${render_args[@]}" target
    "$py" scripts/request_report.py "$run" "$root"
    "$py" scripts/request_limits.py "$run"
    cat "$run/request-results.md"
    cat "$run/hindsight.md"
    exit 0
  fi
  "$py" scripts/validate_replacement.py "$archive" "$run" "$worker" "$root/models" "$root/eres2net.onnx"
  "$py" scripts/report_replacement.py "$run"
  if [[ ${RETAKE_LISTEN:-0} == 1 ]]; then
    "$py" scripts/listen_replacement.py "$run"
  fi
  cat "$run/holdout.md"
  if [[ ${RETAKE_CHECK_ASR:-0} == 1 ]]; then
    "$py" scripts/check_replacement_asr.py "$run" "$root/zipformer-small.tar.bz2"
    cat "$run/asr-check.md"
  fi
  benchmark_outputs
  exit 0
fi
"$py" scripts/run_retake_paper.py bank/bank.json "$run" --engine moss \
  --worker "$worker" --model-dir "$root/models" --speaker-model "$root/eres2net.onnx"
"$py" scripts/report_retake_paper.py "$run" "$run"
"$py" scripts/cpu_enrollment.py bank/bank.json "$run" "$root/eres2net.onnx"
cat "$run/cpu-comparison/paper-results.md"
benchmark_outputs --dev-bank bank
