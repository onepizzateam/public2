"""Post hoc output retry analysis. Whisper triggers retries, Zipformer evaluates."""
import argparse
from pathlib import Path

import jiwer

from benchmark_voice import avg, read, verified
from check_replacement_asr import recognizer, transcribe
from retake_paper_bank import publish_json
from score_retake_pilot import words, sha256


def missing_end(text, transcript):
    expected = words(text).split()
    observed = words(transcript).split()
    return len(observed) < len(expected) and observed[-1:] != expected[-1:]


def choose(text, primary, backup):
    if not missing_end(text, primary):
        return 0, False
    return int(words(backup).split()[-1:] == words(text).split()[-1:]), True


def independent_metrics(text, transcript):
    alignment = jiwer.process_words(words(text), words(transcript))
    return dict(errors=alignment.substitutions + alignment.deletions + alignment.insertions,
                deletions=alignment.deletions, words=len(words(text).split()),
                missing_end=int(missing_end(text, transcript)))


def compare(pairs):
    totals = {}
    for policy, order in (("keep", (0,)), ("guided", (1,)), ("keep_retry", (0, 1)),
                          ("guided_retry", (1, 0))):
        scores = []
        for text, pair in pairs:
            pos, retry = (choose(text, *(pair[i]["whisper"] for i in order))
                          if len(order) == 2 else (0, False))
            picked = pair[order[pos]]
            scores.append(dict(**independent_metrics(text, picked["zipformer"]),
                               **picked["quality"], retried=int(retry), switched=pos))
        result = avg(scores)
        result["wer"] = result["errors"] / result["words"]
        result["deletion_rate"] = result["deletions"] / result["words"]
        totals[policy] = result
    return totals


def transcripts(run, archive, pattern="*/target-*.wav"):
    cache = run / "zipformer-transcripts.json"
    if not cache.exists():
        model = recognizer(archive)
        publish_json(cache, {wav.relative_to(run).as_posix():
                             dict(text=transcribe(model, wav), sha256=sha256(wav))
                             for wav in sorted(run.glob(pattern))})
    return read(cache)


def evaluate(root, archive, dev_bank=None):
    dev = dev_bank is not None
    run = root if dev else root / "run"
    bank = (dev_bank or root / "bank") / "bank.json"
    lines = read(bank)["targets"]
    quality = read(root / "voice-bench.json")["per_render"]
    decoded = transcripts(run, archive)
    speakers = {}
    for speaker in read(bank)["speakers"]:
        folder = run / speaker
        if dev:
            report = read(folder / "report.json")
            decisions = report["decisions"]
            cells = report["targets"]
        else:
            report = read(run / "protocol.json")
            decisions = read(folder / "choices.json")["choices"]
            cells = read(folder / "outcomes.json")
        verified(bank, report["bank_sha256"])
        pairs = {name: [] for name in ("guided", "fixed", "coverage", "uniform")}
        for start in "ab":
            decision = decisions[start]
            choices = {name: decision[name + "_single"][0] if dev else decision[name]
                       for name in ("guided", "coverage")}
            choices["fixed"] = "c"
            for i, text in enumerate(lines):
                variants = {}
                for key in (start, "c", "d"):
                    tag = key * 2 if dev else key
                    row = cells[tag][i]
                    name = f"{speaker}/target-{tag}-{i}.wav"
                    digest = row["wav_sha256" if dev else "sha256"]
                    verified(run / name, digest)
                    if digest != decoded[name]["sha256"]:
                        raise ValueError("Mismatched ASR cache")
                    variants[key] = dict(whisper=row["transcript"], zipformer=decoded[name]["text"],
                                         quality=quality[speaker][key][i])
                for arm in pairs:
                    for key in ("cd" if arm == "uniform" else [choices[arm]]):
                        pairs[arm].append((text, [variants[start], variants[key]]))
        results = compare(pairs["guided"])
        for arm in ("fixed", "coverage", "uniform"):
            results["retry_" + arm] = compare(pairs[arm])["keep_retry"]
        speakers[speaker] = results
    return dict(speakers=speakers, aggregate={p: avg(v[p] for v in speakers.values())
                                              for p in next(iter(speakers.values()))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dev-bank", type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.archive, args.dev_bank)
    publish_json(args.root / "completion-bench.json", result)
    for policy, row in result["aggregate"].items():
        print(policy, row["wer"], row["missing_end"], row["retried"])
