"""Build a private, offline listening sheet for the replacement holdout."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import secrets

from report_replacement import read_json
from score_retake_pilot import sha256
from validate_replacement import HOLDOUT, LINES, STARTERS


def audio_url(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Changed audio input at {path}")
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def tally(root, responses):
    key = read_json(root / "private-assignment.json")
    saved = read_json(responses)
    if saved["session"] != key["session"]:
        raise ValueError("Answers belong to a different listening session")
    metrics = {"resemblance": {"Tie", "Unsure"}, "naturalness": {"Tie", "Unsure"},
               "completeness": {"Both", "Neither", "Unsure"}}
    totals = {name: Counter() for name in metrics}
    for mapping, answers in zip(key["assignments"], saved["answers"], strict=True):
        for name, allowed in metrics.items():
            value = answers.get(name)
            if value not in allowed | {"A", "B"}:
                raise ValueError(f"Invalid or missing answer for {name}")
            totals[name][mapping.get(value, value)] += 1
    return totals


def export(root):
    key = root / "private-assignment.json"
    page = root / "listen.html"
    if key.exists() or page.exists():
        raise FileExistsError("A listening session already exists in this folder.")
    bank = read_json(root / "bank/bank.json")["speakers"]
    rng = secrets.SystemRandom()
    trials = []
    # Rotate through target lines by position, independent of the measured outcomes.
    for i, speaker in enumerate(HOLDOUT):
        folder = root / "run" / speaker
        choices = read_json(folder / "choices.json")["choices"]
        results = read_json(folder / "outcomes.json")
        anchor = bank[speaker]["anchor"]
        reference = audio_url(root / "bank" / anchor["file"], anchor["sha256"])
        for j, start in enumerate(STARTERS):
            index = (2 * i + j) % len(LINES)
            pair = [("starter", start), ("guided", choices[start]["guided"])]
            rng.shuffle(pair)
            trial = {"reference": reference, "text": LINES[index]}
            mapping = {"speaker": speaker, "start": start, "index": index}
            for label, (arm, source) in zip(("A", "B"), pair, strict=True):
                trial[label] = audio_url(folder / f"target-{source}-{index}.wav",
                                         results[source][index]["sha256"])
                mapping[label] = arm
            trials.append((trial, mapping))
    rng.shuffle(trials)
    session = secrets.token_hex(8)
    sheet = {"session": session, "trials": [row for row, _ in trials]}
    template = Path(__file__).with_name("replacement_listen.html").read_text(encoding="utf-8")
    html = template.replace("REPLACE_SESSION_DATA", json.dumps(sheet).replace("<", "\\u003c"))
    key.write_text(json.dumps({"session": session, "assignments": [row for _, row in trials]},
                              indent=2), encoding="utf-8")
    page.write_text(html, encoding="utf-8")
    print(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args()
    if args.answers:
        print(json.dumps(tally(args.root, args.answers), indent=2))
    else:
        export(args.root)
