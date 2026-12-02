"""Run a local, paired first-take versus retake study from an authorized capture manifest."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

from faster_whisper import WhisperModel
import jiwer
import numpy as np

from retake_policy import Probe, compare, export_recovery
from score_retake_pilot import decode_audio, scorer, sha256, words

ROOT = Path(__file__).resolve().parents[1]
ASR_REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
SPEAKER_SHA = "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee"


def capture(manifest_path):
    spec = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if spec.get("authorized_local_study") is not True:
        raise ValueError("The manifest must confirm permission for the local study.")
    samples = {key: spec[key] for key in ("first", "retake", "anchor")}
    paths = {key: (manifest_path.parent / value["wav"]).resolve() for key, value in samples.items()}
    identities = {key: sha256(path) for key, path in paths.items()}
    if len(set(identities.values())) != len(paths):
        raise ValueError("First take, retake and anchor must be separate recordings.")
    probes = spec["development_probes"]
    targets = spec["held_out_targets"]
    if not (2 <= len(probes) <= 8 and 1 <= len(targets) <= 8):
        raise ValueError("Use 2–8 development probes and 1–8 held-out targets.")
    evaluation_text = [words(text) for text in (*probes, *targets)]
    recording_text = {words(value["text"]) for value in samples.values()}
    if (
        "" in recording_text
        or any(not words(text) or len(text) > 400 for text in (*probes, *targets))
        or len(set(evaluation_text)) != len(evaluation_text)
        or set(evaluation_text) & recording_text
    ):
        raise ValueError("Probe and target lines must be distinct from each other and from recorded lines.")
    return paths, identities, probes, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="new directory for private WAVs and report")
    parser.add_argument("--speaker-model", type=Path, required=True)
    parser.add_argument("--max-probe-seconds", type=float, default=90)
    parser.add_argument("--batch-probes", action="store_true", help="Reuse one engine for development probes.")
    args = parser.parse_args()
    if not np.isfinite(args.max_probe_seconds) or args.max_probe_seconds <= 0:
        parser.error("Probe budget must be finite and positive.")
    paths, identities, probes, targets = capture(args.manifest.resolve())
    if sha256(args.speaker_model) != SPEAKER_SHA:
        parser.error("Speaker model SHA-256 does not match the locked evaluator.")
    whisper = WhisperModel(
        "tiny.en", revision=ASR_REVISION, device="cpu", compute_type="int8", cpu_threads=2
    )
    embed = scorer(args.speaker_model)
    anchor = embed(paths["anchor"])
    if anchor is None:
        parser.error("The anchor could not be scored.")
    worker = ROOT / "engine/target/release/audionow-moss-worker.exe"
    worker_hash = sha256(worker)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []

    def render(split, index, take, text, timeout, prepared_timing=None):
        stem = args.output / f"{split}-{index}-{take}"
        wav = stem.with_suffix(".wav")
        script = stem.with_suffix(".txt")
        start = perf_counter()
        item = {"split": split, "index": index, "take": take, "text": text}
        try:
            if prepared_timing is None:
                script.write_text(text, encoding="utf-8")
                result = subprocess.run(
                    [worker, ROOT / "models", paths[take], script, wav],
                    capture_output=True, text=True, timeout=timeout, check=True,
                )
                prepared_timing = result.stdout.strip()
        except subprocess.TimeoutExpired:
            item["failure"] = "deadline_expired"
        except subprocess.CalledProcessError as error:
            item["failure"] = f"worker_exit_{error.returncode}"
        else:
            item["worker_timing"] = prepared_timing
            try:
                segments, _ = whisper.transcribe(decode_audio(wav), language="en", beam_size=5)
                recognized = " ".join(segment.text for segment in segments)
                vector = embed(wav)
                edit = jiwer.process_words(words(text), words(recognized))
                item.update(
                    recognized=recognized, errors=edit.substitutions + edit.deletions + edit.insertions,
                    deletions=edit.deletions,
                    words=len(words(text).split()), cosine=float(np.dot(anchor, vector)) if vector is not None else None,
                    output_sha256=sha256(wav),
                )
            except (OSError, RuntimeError, ValueError):
                item["failure"] = "invalid_output_or_evaluator_error"
        item["wall_seconds"] = round(perf_counter() - start, 3)
        records.append(item)
        return Probe(item.get("errors", 0), item.get("cosine"), "failure" in item)

    evidence = {"first": [], "retake": []}
    deadline = perf_counter() + args.max_probe_seconds
    probe_jobs = [
        (index, take, text)
        for index, text in enumerate(probes)
        for take in (("first", "retake") if index % 2 == 0 else ("retake", "first"))
    ]
    batch_failure = None
    batch_wall = None
    if args.batch_probes:
        command = [worker, "--batch", ROOT / "models"]
        for index, take, text in probe_jobs:
            stem = args.output / f"probe-{index}-{take}"
            source = stem.with_suffix(".txt")
            source.write_text(text, encoding="utf-8")
            command.extend((paths[take], source, stem.with_suffix(".wav")))
        start = perf_counter()
        try:
            remaining = deadline - start
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, args.max_probe_seconds)
            output = subprocess.run(command, capture_output=True, text=True, timeout=remaining, check=True)
            timings = output.stdout.splitlines()
            if len(timings) != len(probe_jobs):
                batch_failure = "batch_incomplete"
        except subprocess.TimeoutExpired:
            batch_failure = "probe_budget_exhausted"
        except subprocess.CalledProcessError:
            batch_failure = "batch_worker_error"
        batch_wall = round(perf_counter() - start, 3)
        if not batch_failure:
            for (index, take, text), timing in zip(probe_jobs, timings, strict=True):
                if perf_counter() >= deadline:
                    break
                evidence[take].append(render("probe", index, take, text, 0, timing))
    else:
        for index, take, text in probe_jobs:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            evidence[take].append(render("probe", index, take, text, remaining))
    probe_wall = round(perf_counter() - (deadline - args.max_probe_seconds), 3)
    if batch_failure:
        decision = {"replace": False, "reason": batch_failure}
    elif perf_counter() > deadline:
        decision = {"replace": False, "reason": "probe_budget_exhausted"}
    else:
        result = compare(evidence["first"], evidence["retake"])
        decision = {"replace": result.replace, "reason": result.reason}
    report = {
        "protocol": "exploratory paired retake v1", "preview_seed": 1234,
        "asr_revision": ASR_REVISION, "speaker_sha256": SPEAKER_SHA,
        "worker_sha256": worker_hash, "reference_sha256": identities,
        "probe_budget_seconds": args.max_probe_seconds, "probe_wall_seconds": probe_wall,
        "batch_worker_seconds": batch_wall, "decision": decision, "renders": records,
    }
    report_path = args.output / "report.json"
    decision_path = args.output / "decision.json"
    with decision_path.open("x", encoding="utf-8") as frozen:
        json.dump(report, frozen, indent=2)
        frozen.write("\n")
    # Keep the development decision separate from the final evaluation report.
    export_checks = []
    for index, text in enumerate(targets):
        for take in ("first", "retake"):
            render("scoring", index, take, text, 180)
        preferred, alternate = records[-2:] if not decision["replace"] else records[-2:][::-1]
        check = export_recovery(preferred, alternate)
        export_checks.append({
            "target_index": index, "default": preferred["take"],
            "suggested": alternate["take"] if check.replace else preferred["take"],
            "reason": check.reason,
        })
    report["line_recovery_diagnostics"] = export_checks
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
