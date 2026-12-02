"""Replay recording policies on a complete synthetic fixture bank."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import av
from faster_whisper import WhisperModel
import jiwer
import numpy as np


def decode_audio(path):
    resample = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(str(path)) as container:
        frames = [
            block.to_ndarray().ravel()
            for frame in container.decode(audio=0)
            for block in resample.resample(frame)
        ]
    frames.extend(block.to_ndarray().ravel() for block in resample.resample(None))
    return np.concatenate(frames).astype(np.float32) / 32768.0


def words(text):
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scorer(path):
    if path is None:
        return None
    import sherpa_onnx

    embedder = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
    )

    def embed(wav):
        stream = embedder.create_stream()
        stream.accept_waveform(16000, decode_audio(wav))
        stream.input_finished()
        if not embedder.is_ready(stream):
            return None
        embedding = np.asarray(embedder.compute(stream))
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm else None

    return embed


def summarize(rows):
    similarity = [row["cosine"] for row in rows if row["cosine"] is not None]
    return {
        "error_words": sum(row["errors"] for row in rows),
        "reference_words": sum(row["words"] for row in rows),
        "wer": sum(row["errors"] for row in rows) / sum(row["words"] for row in rows),
        "mean_cosine": float(np.mean(similarity)) if similarity else None,
        "target_failures": sum(row["failed"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--speaker-model", type=Path)
    parser.add_argument("--asr-revision", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    whisper = WhisperModel(
        "tiny.en", revision=args.asr_revision, device="cpu", compute_type="int8", cpu_threads=2
    )
    embed = scorer(args.speaker_model)
    speakers = sorted({row["speaker"] for row in manifest})
    anchors = {speaker: embed(root / f"{speaker}-anchor.wav") for speaker in speakers} if embed else {}
    rows = {}
    for item in manifest:
        speaker, take, split = (item[key] for key in ("speaker", "take", "split"))
        wav = root / item["output"]
        failed = item["exit"] != 0 or not wav.exists()
        transcription = ""
        cosine = None
        if not failed:
            segments, _ = whisper.transcribe(decode_audio(wav), language="en", beam_size=5)
            transcription = " ".join(segment.text for segment in segments).strip()
            if embed and split == "target" and anchors[speaker] is not None:
                vector = embed(wav)
                if vector is not None:
                    cosine = float(np.dot(anchors[speaker], vector))
        ref = words(item["text"])
        result = jiwer.process_words(ref, words(transcription))
        source = root / item["reference"]
        rms = float(np.sqrt(np.mean(np.square(decode_audio(source)))))
        elapsed = re.search(r"elapsed_ms=(\d+)", item["timing"])
        rows[speaker, take, split] = {
            **item, "failed": failed, "recognized": transcription,
            "errors": result.substitutions + result.deletions + result.insertions,
            "words": len(ref.split()), "cosine": cosine, "reference_rms": rms,
            "elapsed_ms": int(elapsed[1]) if elapsed else None,
            "reference_sha256": sha256(source),
            "output_sha256": sha256(wav) if wav.exists() else None,
        }

    takes = ("first", "repair", "diverse")
    alternatives = takes[1:]
    # Selection reads only the development split. Earliest take wins ties.
    selectors = {
        "first_take": lambda s: "first",
        "same_phrase_repair": lambda s: "repair",
        "fixed_diverse": lambda s: "diverse",
        "signal_level_bank": lambda s: max(
            takes, key=lambda t: rows[s, t, "probe"]["reference_rms"]
        ),
        "development_probe_bank": lambda s: min(
            takes, key=lambda t: (rows[s, t, "probe"]["failed"], rows[s, t, "probe"]["errors"])
        ),
    }
    policies = {}
    for name, choose in selectors.items():
        chosen = {speaker: choose(speaker) for speaker in speakers}
        selected = [rows[speaker, take, "target"] for speaker, take in chosen.items()]
        policies[name] = {"selected": chosen, **summarize(selected)}
    policies["uniform_one_retake_expectation"] = {
        **summarize([rows[s, t, "target"] for s in speakers for t in alternatives]),
        "note": "Totals pool both equally probable branches; expected WER equals pooled WER because every target has equal length.",
    }
    report = {
        "asr": "faster-whisper 1.2.1 tiny.en CPU int8, beam 5",
        "asr_revision": args.asr_revision,
        "speaker_model": args.speaker_model.name if args.speaker_model else None,
        "speaker_model_sha256": sha256(args.speaker_model) if args.speaker_model else None,
        "items": list(rows.values()),
        "policies": policies,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(policies, indent=2))


if __name__ == "__main__":
    main()
