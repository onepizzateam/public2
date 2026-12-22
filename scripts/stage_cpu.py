"""Fetch pinned ONNX CPU assets and evaluation checkpoints."""

from pathlib import Path
import sys

from faster_whisper.utils import download_model
from huggingface_hub import snapshot_download

from run_guided_retake import ASR_REVISION, SPEAKER_SHA
from score_retake_pilot import sha256

root = Path(sys.argv[1])
if sha256(root / "eres2net.onnx") != SPEAKER_SHA:
    raise ValueError("Unexpected ERes2Net checksum")
download_model("tiny.en", revision=ASR_REVISION)
for name, revision in (
    ("MOSS-TTS-Nano-100M-ONNX", "f52645cb467506d8e18e746ddd59482685b74e58"),
    ("MOSS-Audio-Tokenizer-Nano-ONNX", "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"),
):
    print(f"Preparing {name}", flush=True)
    snapshot_download(f"OpenMOSS-Team/{name}", revision=revision,
                      local_dir=root / "models" / name,
                      allow_patterns=["*.onnx", "*.data", "*.model", "*.json"])
