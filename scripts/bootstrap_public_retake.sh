#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --inside-budget ]]; then
  shift
elif [[ ${1:-} != --stage-only ]]; then
  exec timeout --signal=TERM --kill-after=20s 85m bash "$0" --inside-budget "$@"
fi
mode=${1:---run}
if [[ "$mode" != --run && "$mode" != --stage-only ]]; then
  echo "Usage: bash retake.sh [--stage-only]" >&2
  exit 2
fi

root=${RETAKE_ROOT:-"$PWD/.retake-remote"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
repo="$root/source"
if [[ ! -e "$repo/.git" ]]; then
  git clone --depth=1 --branch main https://github.com/onepizzateam/public2.git "$repo"
else
  git -C "$repo" pull --ff-only origin main
fi
cd "$repo"
printf 'Retake source revision: %s\n' "$(git rev-parse HEAD)"

export HF_HOME="${HF_HOME:-$root/huggingface}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
base=
for candidate in "${RETAKE_PYTHON:-python3.12}" python3; do
  if "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))' 2>/dev/null; then
    base=$candidate
    break
  fi
done

if [[ ! -x "$root/venv/bin/python" ]]; then
  if [[ -n "$base" ]] && "$base" -m venv --system-site-packages "$root/venv"; then
    :
  else
    if ! command -v uv >/dev/null && [[ ! -x "$root/bin/uv" ]]; then
      curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$root/bin" sh
    fi
    export PATH="$root/bin:$PATH"
    export UV_PYTHON_INSTALL_DIR="$root/python"
    uv venv --python 3.12 --seed "$root/venv"
  fi
fi
python_bin="$root/venv/bin/python"
cuda_wheel="${RETAKE_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
if ! "$python_bin" -c 'import torch, torchaudio; assert torch.version.cuda' >/dev/null 2>&1; then
  "$python_bin" -m pip install --disable-pip-version-check --ignore-installed --index-url "$cuda_wheel" \
    torch==2.8.0 torchaudio==2.8.0
fi
if [[ "$mode" == --run ]]; then
  "$python_bin" -c 'import torch; assert torch.cuda.device_count() == 4, "Need four visible CUDA GPUs"'
fi

install_id=$(git hash-object scripts/retake-pilot-requirements.txt)
install_marker="$root/venv/.retake-deps-$install_id-qwen-0.1.1"
if [[ ! -f "$install_marker" ]]; then
  "$python_bin" -m pip install --disable-pip-version-check \
    -r scripts/retake-pilot-requirements.txt qwen-tts==0.1.1
  "$python_bin" -c 'import qwen_tts, torchaudio, faster_whisper, sherpa_onnx'
  touch "$install_marker"
fi

speaker_model="$root/eres2net.onnx"
if [[ ! -f "$speaker_model" ]]; then
  curl -fLsS --retry 3 \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx \
    -o "$speaker_model.part"
  mv "$speaker_model.part" "$speaker_model"
fi
model=$("$python_bin" - "$speaker_model" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from faster_whisper.utils import download_model
from huggingface_hub import snapshot_download
from run_guided_retake import ASR_REVISION, SPEAKER_SHA
from run_retake_paper import QWEN_REVISION
from score_retake_pilot import sha256

assert sha256(Path(sys.argv[1])) == SPEAKER_SHA, "Speaker evaluator checksum mismatch"
download_model("tiny.en", revision=ASR_REVISION)
print(snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base", revision=QWEN_REVISION))
PY
)

if [[ "$mode" == --stage-only ]]; then
  printf 'Dependencies, evaluator and model cached in %s\n' "$root"
  exit 0
fi
mkdir -p "$root/results"
run="$root/results/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
printf 'Worker logs and results: %s\n' "$run"
export PYTHON="$python_bin"
export RETAKE_OUTER_DEADLINE=1
bash scripts/run_retake_paper_a100.sh bank/bank.json "$model" "$speaker_model" "$run"
printf 'Finished: %s/paper-results.md\n' "$run"
