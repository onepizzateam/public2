#!/usr/bin/env bash
set -euo pipefail

mode=${1:---cpu}
case "$mode" in
  --cpu|--holdout|--acquire|--crossed|--stage-only|--gpu|--stage-gpu) ;;
  *) echo 'Usage: bash retake.sh [--cpu|--holdout|--acquire|--crossed|--stage-only|--gpu|--stage-gpu]' >&2; exit 2 ;;
esac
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
printf 'Retake %s on revision %s\n' "$mode" "$(git rev-parse HEAD)"
export RETAKE_ROOT="$root"
if [[ "$mode" == --gpu || "$mode" == --stage-gpu ]]; then
  if [[ "$mode" == --stage-gpu ]]; then exec bash scripts/bootstrap_qwen.sh --stage-only; fi
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
  exec bash scripts/bootstrap_qwen.sh
fi
exec bash scripts/run_cpu.sh "$mode"
