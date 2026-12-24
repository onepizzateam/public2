"""Post hoc CPU ASR sensitivity analysis on the same locked target files."""

import argparse
from pathlib import Path
from statistics import mean
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import jiwer
import sherpa_onnx

from report_replacement import analyze, read_json
from retake_paper_bank import publish_json
from score_retake_pilot import decode_audio, sha256, words
from validate_replacement import DIAGNOSTICS, HOLDOUT, LINES, STARTERS
from run_retake_paper import CANDIDATES, acquisition


MODEL = "sherpa-onnx-zipformer-small-en-2023-06-26"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL}.tar.bz2"
DIGEST = "c8bff1091c26c49731cddbcd60ef18061142ea11523df1b73bf1b14451b9c15e"


def recognizer(archive):
    if not archive.exists():
        part = archive.with_suffix(".part")
        urlretrieve(URL, part)
        if sha256(part) != DIGEST:
            raise ValueError("Invalid Zipformer download")
        part.replace(archive)
    if sha256(archive) != DIGEST:
        raise ValueError("Invalid Zipformer archive")
    files = {f"{name}-epoch-99-avg-1.onnx": name for name in ("encoder", "decoder", "joiner")}
    files["tokens.txt"] = "tokens"
    with TemporaryDirectory() as tmp, tarfile.open(archive, "r|bz2") as stream:
        paths = {}
        for entry in stream:
            name = Path(entry.name).name
            if entry.name == f"{MODEL}/{name}" and name in files and entry.isfile():
                dest = Path(tmp) / name
                dest.write_bytes(stream.extractfile(entry).read())
                paths[files[name]] = str(dest)
        if len(paths) != 4:
            raise ValueError("Incomplete model")
        return sherpa_onnx.OfflineRecognizer.from_transducer(**paths, num_threads=2)


def transcribe(model, wav):
    stream = model.create_stream()
    stream.accept_waveform(16000, decode_audio(wav))
    model.decode_stream(stream)
    return words(stream.result.text)


def score(root, archive):
    primary = analyze(root)
    model = recognizer(archive)
    speakers = {}
    disagreements = 0
    audit = []
    sensitivity = {}
    homophone_changes = 0
    bank = read_json(root / "bank/bank.json")["speakers"]
    for speaker in HOLDOUT:
        folder = root / "run" / speaker
        clips = bank[speaker]
        sensitivity[speaker] = {}
        original = read_json(folder / "choices.json")["probes"]
        for start in STARTERS:
            texts = {k: clips[k]["text"] for k in CANDIDATES}
            starter = clips[start]["text"]
            frozen = primary["choices"][speaker][start]["guided"]
            first, second = original[start]
            if words(first.get("transcript", "")) == "the fairy leaves before sunrise":
                _, alternate = acquisition(texts, starter, [dict(first, errors=0), second], DIAGNOSTICS)
                homophone_changes += alternate != frozen
            probes = []
            for i, text in enumerate(DIAGNOSTICS):
                hypothesis = transcribe(model, folder / f"probe-{start}-{i}.wav")
                alignment = jiwer.process_words(words(text), hypothesis)
                probes.append(dict(errors=alignment.substitutions + alignment.insertions + alignment.deletions,
                                   words=len(words(text).split())))
            _, selected = acquisition(texts, starter, probes, DIAGNOSTICS)
            sensitivity[speaker][start] = selected != frozen
        outcomes = read_json(folder / "outcomes.json")
        sources = {}
        for key, rows in outcomes.items():
            errors = total = 0
            for i, row in enumerate(rows):
                hypothesis = transcribe(model, folder / f"target-{key}-{i}.wav")
                ref = words(LINES[i])
                alignment = jiwer.process_words(ref, hypothesis)
                errors += alignment.substitutions + alignment.insertions + alignment.deletions
                total += len(ref.split())
                whisper = words(row["transcript"])
                disagreements += hypothesis != whisper
                audit.append(dict(speaker=speaker, key=key, line=i, whisper=whisper, zipformer=hypothesis))
            sources[key] = errors / total
        choices = primary["choices"][speaker]
        metrics = {policy: mean(sources[choices[start][policy]] for start in STARTERS)
                   for policy in ("keep", "fixed", "coverage", "guided")}
        metrics["uniform"] = mean(sources[key] for key in CANDIDATES)
        speakers[speaker] = metrics
    aggregate = {policy: mean(s[policy] for s in speakers.values()) for policy in primary["aggregate"]}
    publish_json(root / "transcript-audit.json", audit)
    publish_json(root / "asr-check.json", dict(model=URL, archive_sha256=DIGEST, speakers=speakers,
                                              hypothetical_request_changes=sensitivity,
                                              fairy_ferry_sensitivity=homophone_changes,
                                              aggregate=aggregate, disagreements=disagreements))
    lines = ["# Post hoc recognizer check", "",
             f"[Zipformer small]({URL}) disagreed with Whisper tiny.en on {disagreements}/{len(audit)} "
             "normalized transcripts. Both recognizers scored identical files with unchanged decisions. "
             "Shared mistakes are possible. Neither recognizer measures voice likeness.", "",
             "| Policy | Whisper WER | Zipformer WER |", "|---|---:|---:|"]
    for name, value in aggregate.items():
        lines.append(f"| {name} | {primary['aggregate'][name]['wer']:.2%} | {value:.2%} |")
    switches = sum(sum(states.values()) for states in sensitivity.values())
    lines += ["", f"Separately, substituting Zipformer for Whisper on just the diagnostic probes "
              f"would change {switches}/8 requests. Giving Whisper credit when the only difference "
              f"on the first probe is fairy versus ferry would change {homophone_changes}/8 requests. "
              "This single-word check was chosen after inspecting the transcripts. The table retains "
              "all original requests."]
    (root / "asr-check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    score(args.root, args.archive)
