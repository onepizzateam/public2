"""Render the locked Retake factorial, freeze decisions, and export evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic

from retake_paper_bank import ARCHIVE_SHA, PROBES, SPEAKERS, TARGETS, publish_json
from run_guided_retake import ASR_REVISION, SPEAKER_SHA
from score_retake_pilot import decode_audio, scorer, sha256, words


CLIPS = "abcd"
STARTERS = "ab"
CANDIDATES = "cd"
NATIVE = tuple((clip, clip) for clip in CLIPS)
CROSSED = tuple(pair for start in STARTERS for take in CANDIDATES
                for pair in ((start, take), (take, start)))
DIAGNOSTIC = tuple(pair for start in STARTERS
                   for pair in (("filtered_" + start, start), (start, "filtered_" + start)))
QWEN_REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
QWEN_PACKAGE = "0.1.1"
SEED = 1234


def trigrams(text):
    return {word[index:index + 3] for word in words(text).split()
            for index in range(len(word) - 2)}


def acquisition(candidate_texts, starter_text, incumbent):
    """Rank texts using incumbent failures, with ordinary coverage as fallback."""
    known = trigrams(starter_text)
    gaps = {take: trigrams(candidate_texts[take]) - known for take in CANDIDATES}
    weights = [row["errors"] / row["words"] for row in incumbent]
    coverage = max(CANDIDATES, key=lambda take: len(gaps[take]))
    guided = max(CANDIDATES, key=lambda take: (
        sum(weight * len(gaps[take] & trigrams(text))
            for weight, text in zip(weights, PROBES, strict=True)),
        len(gaps[take]),
    ))
    return coverage, guided


def probe_rejections(candidate, incumbent, starter):
    rejected = set()
    for new, base in zip(candidate, incumbent, strict=True):
        if new["failed"]:
            rejected.add("invalid_render")
        if new["errors"] > base["errors"]:
            rejected.add("word_errors")
        if new["deletions"] > base["deletions"]:
            rejected.add("deletions")
        new_similarity = new["similarities"][starter]
        old_similarity = base["similarities"][starter]
        if new_similarity is None or (old_similarity is not None
                                      and new_similarity < old_similarity - 0.03):
            rejected.add("starter_similarity")
    return rejected


def intervention_pressure(rows, base, start):
    transcription = sum((new["errors"] - old["errors"]) / old["words"]
                        for new, old in zip(rows, base, strict=True)) / len(base)
    likeness = sum((old["similarities"][start] or 0) - (new["similarities"][start] or 0)
                   for new, old in zip(rows, base, strict=True)) / len(base)
    return transcription + likeness


def decision(clips, probe, split, diagnostic=None):
    candidate_texts = {take: clips[take]["text"] for take in CANDIDATES}
    result = {}
    for start in STARTERS:
        incumbent = (start, start)
        coverage, guided = acquisition(candidate_texts, clips[start]["text"], probe[incumbent])

        def route(take, mode):
            alternatives = {"single": [(take, take)], "split": [(start, take)],
                            "split_reverse": [(take, start)]}
            options = [incumbent, *alternatives[mode]]
            old = probe[incumbent]

            def allowed(pair):
                return pair == incumbent or not probe_rejections(probe[pair], old, start)

            return min((pair for pair in options if allowed(pair)), key=lambda pair: (
                sum(row["failed"] for row in probe[pair]),
                sum(row["errors"] for row in probe[pair]),
                sum(row["deletions"] for row in probe[pair]),
                -sum(row["similarities"][start] or 0 for row in probe[pair]),
            ))

        policies = {"first": (None, incumbent)}
        for name, take in (("fixed", "c"), ("coverage", coverage), ("guided", guided),
                           ("random_c", "c"), ("random_d", "d")):
            policies[f"{name}_single"] = (take, route(take, "single"))
            if split:
                policies[f"{name}_split"] = (take, route(take, "split"))
                policies[f"{name}_split_reverse"] = (take, route(take, "split_reverse"))
        if diagnostic:
            base = probe[incumbent]
            filtered = "filtered_" + start
            evidence = {"single": diagnostic[start, filtered],
                        "reverse": diagnostic[filtered, start]}
            pressure = {name: intervention_pressure(rows, base, start)
                        for name, rows in evidence.items()}
            first = "single" if any(row["deletions"] for row in base) else "reverse"
            always = max(pressure, key=pressure.get)
            use_second = pressure[first] < 0.05

            def diagnostic_action(name):
                take = coverage
                if name == "single":
                    _, take = acquisition(candidate_texts, clips[start]["text"], evidence[name])
                return take, route(take, "split" if name == "single" else "split_reverse")

            always_action = diagnostic_action(always)
            policies["diagnostic_always"] = (*always_action, 4)
            policies["diagnostic_selective"] = (
                *(always_action if use_second else diagnostic_action(first)), 4 if use_second else 2
            )
            for name in pressure:
                policies[f"diagnostic_random_{name}"] = (
                    *(always_action if use_second else diagnostic_action(name)), 4 if use_second else 2
                )
        result[start] = policies
    return result


class Qwen:
    def __init__(self, model_dir, clips, batch_size=8, diagnostics=False):
        from huggingface_hub import constants
        from qwen_tts import Qwen3TTSModel
        import soundfile
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen requires a CUDA worker for this run.")
        if version("qwen-tts") != QWEN_PACKAGE:
            raise RuntimeError(f"Use qwen-tts=={QWEN_PACKAGE}.")
        if model_dir.name != QWEN_REVISION or not (model_dir / "config.json").is_file():
            raise ValueError(f"Use the cached Qwen snapshot named {QWEN_REVISION}.")
        if not constants.HF_HUB_OFFLINE:
            raise ValueError("Set HF_HUB_OFFLINE=1 after staging the pinned snapshot.")
        self.torch, self.soundfile = torch, soundfile
        self.batch_size = batch_size
        self.identity = {"revision": QWEN_REVISION, "qwen_tts": QWEN_PACKAGE,
                         "torch": torch.__version__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(), "seed": SEED,
                         "max_new_tokens": 192, "attention": "sdpa",
                         "decoding": "greedy", "batch_size": batch_size,
                         "diagnostic": "lowpass-2400-3200Hz-v1" if diagnostics else None}
        self.model = Qwen3TTSModel.from_pretrained(str(model_dir), device_map="cuda:0",
                                                 dtype=torch.bfloat16, attn_implementation="sdpa")
        self.prompts = {}
        for name in CLIPS:
            clip = clips[name]
            [item] = self.model.create_voice_clone_prompt(ref_audio=str(clip["path"]),
                                                           ref_text=clip["text"])
            if item.ref_code is None or not item.icl_mode:
                raise RuntimeError("Expected an upstream full in-context prompt.")
            self.prompts[name] = item
        if diagnostics:
            for name in STARTERS:
                clip = clips[name]
                audio = diagnostic_audio(decode_audio(clip["path"]))
                [item] = self.model.create_voice_clone_prompt(ref_audio=(audio, 16000),
                                                               ref_text=clip["text"])
                self.prompts["filtered_" + name] = item

    def render_batch(self, jobs):
        self.torch.manual_seed(SEED)
        prompts = []
        for pair, _, _ in jobs:
            embedding, context = (self.prompts[name] for name in pair)
            prompts.append(context if pair[0] == pair[1] else replace(
                context, ref_spk_embedding=embedding.ref_spk_embedding
            ))
        waves, rate = self.model.generate_voice_clone(
            text=[text for _, text, _ in jobs], language="English", voice_clone_prompt=prompts,
            non_streaming_mode=True, max_new_tokens=192,
            do_sample=False, subtalker_dosample=False,
        )
        for (_, _, wav), audio in zip(jobs, waves, strict=True):
            self.soundfile.write(wav, audio, rate)

    def render_with_oom_retry(self, jobs):
        try:
            self.render_batch(jobs)
            return
        except self.torch.OutOfMemoryError:
            if len(jobs) == 1:
                raise
        self.torch.cuda.empty_cache()
        half = len(jobs) // 2
        self.batch_size = min(self.batch_size, max(1, half))
        self.render_with_oom_retry(jobs[:half])
        self.render_with_oom_retry(jobs[half:])


def diagnostic_audio(audio):
    """Remove high-frequency detail while retaining duration and transcript."""
    import numpy as np

    spectrum = np.fft.rfft(audio)
    hz = np.fft.rfftfreq(len(audio), 1 / 16000)
    taper = np.clip((3200 - hz) / 800, 0, 1)
    return np.fft.irfft(spectrum * taper, n=len(audio)).astype(np.float32)


class Moss:
    def __init__(self, worker, model_dir, clips):
        self.worker, self.model_dir, self.clips = worker, model_dir, clips
        checkpoints = sorted(path for path in model_dir.rglob("*") if path.is_file())
        if not checkpoints:
            raise ValueError("MOSS model directory is empty.")
        self.identity = {"worker_sha256": sha256(worker), "seed": SEED,
                         "models_sha256": {path.relative_to(model_dir).as_posix(): sha256(path)
                                           for path in checkpoints}}

    def render_batch(self, jobs, timeout):
        command = [self.worker, "--batch", self.model_dir]
        for pair, text, wav in jobs:
            script = wav.with_suffix(".txt")
            script.write_text(text, encoding="utf-8")
            command.extend((self.clips[pair[0]]["path"], script, wav))
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if process.returncode:
            print(f"MOSS worker exit {process.returncode}; missing outputs count as failures.", flush=True)
        return process.stdout.splitlines()


def make_evaluator(speaker_model):
    from faster_whisper import WhisperModel
    import jiwer
    import numpy as np

    if sha256(speaker_model) != SPEAKER_SHA:
        raise ValueError("Expected the locked ERes2Net evaluator.")
    whisper = WhisperModel("tiny.en", revision=ASR_REVISION, device="cpu",
                           compute_type="int8", cpu_threads=2)
    embed = scorer(speaker_model)

    def evaluate(path, text, references):
        transcript, error = "", None
        similarities = dict.fromkeys(references)
        try:
            if not path.is_file():
                raise FileNotFoundError(path.name)
            segments, _ = whisper.transcribe(decode_audio(path), language="en", beam_size=5)
            transcript = " ".join(part.text for part in segments)
            vector = embed(path)
            if vector is not None:
                for key, reference in references.items():
                    cosine = float(np.dot(reference, vector))
                    similarities[key] = cosine if np.isfinite(cosine) else None
        except (OSError, ValueError, RuntimeError) as caught:
            error = type(caught).__name__
        alignment = jiwer.process_words(words(text), words(transcript))
        tail = (bool(alignment.alignments[0]) and
                alignment.alignments[0][-1].type == "delete")
        return {"errors": alignment.substitutions + alignment.insertions + alignment.deletions,
                "deletions": alignment.deletions, "tail_delete": tail,
                "words": len(words(text).split()), "failed": error is not None,
                "error": error, "cosine": similarities.get("anchor"),
                "similarities": similarities, "transcript": transcript}

    return embed, evaluate


def load_bank(bank):
    manifest = json.loads(bank.read_text(encoding="utf-8"))
    if (manifest["protocol"] != "retake-enrollment-v1"
            or manifest.get("archive_sha256") != ARCHIVE_SHA
            or tuple(manifest["speakers"]) != SPEAKERS
            or tuple(manifest["probes"]) != PROBES or tuple(manifest["targets"]) != TARGETS):
        raise ValueError("Bank does not match the locked protocol.")
    identities = set()
    for clips in manifest["speakers"].values():
        if set(clips) != {*CLIPS, "anchor"}:
            raise ValueError("Expected two starters, two candidates and an anchor.")
        for clip in clips.values():
            name = Path(clip["file"])
            if name.name != clip["file"] or name.suffix != ".wav":
                raise ValueError("Expected a WAV basename in the bank.")
            clip["path"] = bank.parent / name
            identity = sha256(clip["path"])
            if identity != clip["sha256"] or identity in identities:
                raise ValueError("Unexpected or duplicated audio source.")
            identities.add(identity)
    return manifest["speakers"]


def run(args):
    start = monotonic()
    deadline = None if args.max_minutes is None else start + args.max_minutes * 60
    manifest = load_bank(args.bank)
    embed, evaluate = make_evaluator(args.speaker_model)
    pairs = NATIVE + CROSSED if args.engine == "qwen" else NATIVE
    args.output.mkdir(parents=True, exist_ok=True)
    for speaker in args.speakers:
        clips = manifest[speaker]
        folder = args.output / speaker
        folder.mkdir(exist_ok=False)
        print(f"{speaker}: preparing {args.engine} and scoring references", flush=True)
        starters = {name: embed(clips[name]["path"]) for name in STARTERS}
        anchor = embed(clips["anchor"]["path"])
        if any(vector is None for vector in (*starters.values(), anchor)):
            raise RuntimeError("Starter or independent anchor could not be embedded.")
        if args.reuse_wavs:
            engine = None
            reused = args.reuse_wavs / speaker
            saved = json.loads((reused / "report.json").read_text(encoding="utf-8"))
            if saved["engine"] != args.engine or saved["bank_sha256"] != sha256(args.bank):
                raise ValueError("Cached renders do not match this engine or locked bank.")
            identity = saved["identity"]
        else:
            engine = (Qwen(args.model_dir, clips, args.batch_size, args.reference_diagnostics)
                      if args.engine == "qwen"
                      else Moss(args.worker, args.model_dir, clips))
            identity = engine.identity
        source = {name: {key: value for key, value in clip.items() if key != "path"}
                  for name, clip in clips.items()}

        def phase(stage, texts):
            phase_pairs = (pairs + DIAGNOSTIC if stage == "probe" and args.reference_diagnostics
                           else pairs)
            jobs = [(pair, text, folder / f"{stage}-{''.join(pair)}-{index}.wav")
                    for pair in phase_pairs for index, text in enumerate(texts)]
            print(f"{speaker}: {stage} matrix, {len(jobs)} cells", flush=True)
            references = starters if stage == "probe" else {"anchor": anchor}

            def score_job(job, render_seconds=None):
                _, text, wav = job
                return {**evaluate(wav, text, references),
                        "wav_sha256": sha256(wav) if wav.is_file() else None,
                        "render_seconds": render_seconds}

            timing = {}
            if args.reuse_wavs:
                records = saved["probes" if stage == "probe" else "targets"]
                if stage == "probe" and args.reference_diagnostics:
                    records = {**records, **saved["diagnostic_probes"]}
                old_timing = reused / f"{stage}-timing.json"
                if old_timing.is_file():
                    shutil.copyfile(old_timing, folder / old_timing.name)
                lines = (json.loads(old_timing.read_text(encoding="utf-8")).get("worker_lines", [])
                         if old_timing.is_file() else [])
                for pair, _, wav in jobs:
                    index = int(wav.stem.rsplit("-", 1)[1])
                    record = records["".join(pair)][index]
                    timing[wav.name] = record["render_seconds"]
                    expected = record["wav_sha256"]
                    if expected is not None:
                        original = reused / wav.name
                        if sha256(original) != expected:
                            raise ValueError(f"Cached audio checksum mismatch for {wav.name}.")
                        shutil.copyfile(original, wav)
            elif isinstance(engine, Moss):
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Run time exhausted before starting the MOSS phase.")
                started = monotonic()
                lines = engine.render_batch(jobs, remaining)
                publish_json(folder / f"{stage}-timing.json",
                             {"wall_seconds": monotonic() - started, "worker_lines": lines})
            else:
                cursor = 0
                batches = []
                results = []
                with ThreadPoolExecutor(max_workers=1) as scoring_lane:
                    while cursor < len(jobs):
                        if deadline is not None and monotonic() >= deadline:
                            raise TimeoutError("Run time exhausted between renders.")
                        batch = jobs[cursor:cursor + engine.batch_size]
                        started = monotonic()
                        engine.render_with_oom_retry(batch)
                        elapsed = monotonic() - started
                        batches.append({"wall_seconds": elapsed, "files": [wav.name for _, _, wav in batch]})
                        results.extend(scoring_lane.submit(score_job, job) for job in batch)
                        cursor += len(batch)
                    metrics = {pair: [] for pair in phase_pairs}
                    for (pair, _, _), result in zip(jobs, results, strict=True):
                        metrics[pair].append(result.result())
                publish_json(folder / f"{stage}-timing.json", {"batches": batches})
                return metrics
            for line, (_, _, wav) in zip(lines, jobs):
                elapsed = re.search(r"\belapsed_ms=(\d+)\b", line)
                if elapsed:
                    timing[wav.name] = int(elapsed[1]) / 1000
            metrics = {pair: [] for pair in phase_pairs}
            for job in jobs:
                pair, _, wav = job
                metrics[pair].append(score_job(job, timing.get(wav.name)))
            return metrics

        probes = phase("probe", PROBES)
        diagnostic = {pair: probes.pop(pair) for pair in DIAGNOSTIC} if args.reference_diagnostics else {}
        choices = decision(clips, probes, bool(args.engine == "qwen"), diagnostic)
        report = {"speaker": speaker, "engine": args.engine, "identity": identity,
                  "decision_protocol": "starter-only-probes-v1",
                  "rescored_cached_waveforms": bool(args.reuse_wavs),
                  "bank_sha256": sha256(args.bank), "asr_revision": ASR_REVISION,
                  "speaker_model_sha256": SPEAKER_SHA, "clips": source, "decisions": choices,
                  "diagnostic_probes": {"".join(pair): rows for pair, rows in diagnostic.items()},
                  "probes": {"".join(pair): rows for pair, rows in probes.items()}}
        publish_json(folder / "decisions.json", report)
        print(f"{speaker}: decisions frozen", flush=True)
        targets = phase("target", TARGETS)
        report["targets"] = {"".join(pair): rows for pair, rows in targets.items()}
        report["elapsed_seconds"] = monotonic() - start
        publish_json(folder / "report.json", report)
        print(f"{speaker}: completed {sum(map(len, probes.values())) + sum(map(len, targets.values())) + sum(map(len, diagnostic.values()))} cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=("moss", "qwen"), required=True)
    parser.add_argument("--speaker-model", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--reuse-wavs", type=Path, help="Rescore a matching completed run.")
    parser.add_argument("--speakers", nargs="+", choices=SPEAKERS, default=SPEAKERS)
    parser.add_argument("--max-minutes", type=int, help="Optional worker limit in minutes")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--reference-diagnostics", action="store_true")
    args = parser.parse_args()
    if ((not args.reuse_wavs and (not args.model_dir or (args.engine == "moss" and not args.worker)))
            or (args.max_minutes is not None and args.max_minutes <= 0)
            or not 1 <= args.batch_size <= 32
            or (args.reference_diagnostics and args.engine != "qwen")
            or len(set(args.speakers)) != len(args.speakers)):
        parser.error("Provide models/worker or a cached run. Use unique speakers and a positive limit if supplied.")
    run(args)
