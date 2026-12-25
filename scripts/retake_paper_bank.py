"""Lock a small, balanced bank of real LibriSpeech recordings before synthesis."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
import wave

import numpy as np

from score_retake_pilot import decode_audio, sha256, words


ARCHIVE_SHA = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"
SPEAKERS = ("1089", "1284", "1995", "1580")
PROBES = (
    "Five fresh peaches fell beside the yellow bicycle.",
    "The small gray dog waited quietly by the bridge.",
)
TARGETS = (
    "Please send the blue folder to the front desk before lunch.",
    "The driver checked the mirrors and moved through the narrow gate.",
    "I can bring three clean towels when we reach the station.",
)


def stable(value):
    return hashlib.sha256(f"retake-enrollment-v1:{value}".encode()).hexdigest()


def publish_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def lock(archive, output, *, speakers=SPEAKERS, probes=PROBES, targets=TARGETS,
         protocol="retake-enrollment-v1"):
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError("Expected the original OpenSLR LibriSpeech test-clean archive.")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"protocol": protocol, "archive_sha256": ARCHIVE_SHA,
                "probes": probes, "targets": targets, "speakers": {}}
    texts = {}
    with tarfile.open(archive, "r|gz") as bank:
        sources = {}
        for member in bank:
            match = re.fullmatch(r"LibriSpeech/test-clean/(\d+)/(\d+)/([^/]+)", member.name)
            if not match or not member.isfile() or match[1] not in speakers:
                continue
            if match[3].endswith(".trans.txt"):
                for line in bank.extractfile(member).read().decode("utf-8").splitlines():
                    name, text = line.split(" ", 1)
                    texts[name] = text
            elif match[3].endswith(".flac"):
                sources[Path(match[3]).stem] = bank.extractfile(member).read()
        for speaker in speakers:
            choices = []
            transcripts = {words(text) for text in probes + targets}
            for name in sorted(sources, key=stable):
                if not name.startswith(f"{speaker}-") or name not in texts:
                    continue
                text = words(texts[name])
                if text in transcripts or not 7 <= len(text.split()) <= 15:
                    continue
                temporary = output / "scratch.flac"
                temporary.write_bytes(sources[name])
                audio = decode_audio(temporary)
                temporary.unlink()
                seconds = len(audio) / 16000
                if not 4 <= seconds <= 6:
                    continue
                choices.append((name, audio, seconds))
                transcripts.add(text)
            if len(choices) < 5:
                raise ValueError(f"Need five distinct eligible clips for {speaker}.")
            # Match the two candidate costs before any engine touches the bank.
            keep = list(choices[:2])
            rest = choices[2:]
            for index, candidate in enumerate(rest):
                other = next((item for item in rest[index + 1:]
                              if abs(candidate[2] - item[2]) <= 0.35
                              and abs(len(words(texts[candidate[0]]).split())
                                      - len(words(texts[item[0]]).split())) <= 2), None)
                if other:
                    keep.extend((candidate, other))
                    break
            if len(keep) != 4:
                raise ValueError(f"No duration-matched candidate pair for {speaker}.")
            used = {item[0] for item in keep}
            anchor = next(item for item in rest if item[0] not in used)
            keep.append(anchor)
            clips = {}
            for role, (name, audio, seconds) in zip(("a", "b", "c", "d", "anchor"), keep, strict=True):
                wav = output / f"{name}.wav"
                with wave.open(str(wav), "wb") as pcm:
                    pcm.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    pcm.writeframes(np.rint(audio * 32768).astype("<i2").tobytes())
                clips[role] = {"id": name, "file": wav.name, "text": texts[name],
                               "seconds": seconds, "sha256": sha256(wav)}
            manifest["speakers"][speaker] = clips
    publish_json(output / "bank.json", manifest)
    count = sum(len(clips) for clips in manifest['speakers'].values())
    print(f"Locked {len(manifest['speakers'])} speakers and {count} recordings in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lock(args.archive, args.output)
