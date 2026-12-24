"""Repeat the forced-replacement contrast on separate speakers and prompts."""

import argparse
import json
from pathlib import Path

from retake_paper_bank import SPEAKERS, lock, publish_json
from run_retake_paper import CANDIDATES, STARTERS, Moss, acquisition, make_evaluator
from score_retake_pilot import sha256


HOLDOUT = ("61", "237", "260", "5683")
DIAGNOSTICS = ("The ferry leaves before sunrise.", "Did you close the kitchen window?")
LINES = ("Please leave the parcel inside the porch.",
         "She never said the ticket was free.",
         "We changed trains just after midnight.")


def validate(bank_dir, output, worker, models, speaker_model):
    manifest = bank_dir / "bank.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if (tuple(data["speakers"]) != HOLDOUT or set(HOLDOUT) & set(SPEAKERS)
            or tuple(data["probes"]) != DIAGNOSTICS or tuple(data["targets"]) != LINES):
        raise ValueError("Unexpected holdout bank")
    embed, evaluate = make_evaluator(speaker_model)
    output.mkdir(parents=True, exist_ok=False)
    publish_json(output / "protocol.json", {
        "primary": "speaker mean WER of guided replacement minus keeping the starter",
        "secondary": ["fixed c", "coverage replacement", "uniform replacement", "deletions", "cosine"],
        "bank_sha256": sha256(manifest), "worker_sha256": sha256(worker),
        "speaker_sha256": sha256(speaker_model), "script_sha256": sha256(Path(__file__)),
        "speakers": HOLDOUT, "probes": DIAGNOSTICS, "targets": LINES,
    })
    for speaker, clips in data["speakers"].items():
        folder = output / speaker
        folder.mkdir()
        for clip in clips.values():
            path = bank_dir / clip["file"]
            if sha256(path) != clip["sha256"]:
                raise ValueError("Recording checksum mismatch")
            clip["path"] = path
        engine = Moss(worker, models, clips)

        def render(stage, keys, texts, references):
            jobs = [((key, key), text, folder / f"{stage}-{key}-{i}.wav")
                    for key in keys for i, text in enumerate(texts)]
            timing = engine.render_batch(jobs, None)
            if len(timing) != len(jobs):
                raise RuntimeError(f"Incomplete {speaker} {stage} batch")
            rows = {key: [] for key in keys}
            for (pair, text, wav), line in zip(jobs, timing, strict=True):
                row = evaluate(wav, text, references)
                if row["failed"] or (references and row["cosine"] is None):
                    raise ValueError(f"Unscorable {wav}")
                rows[pair[0]].append({**row, "timing": line, "sha256": sha256(wav)})
            return rows

        probes = render("probe", STARTERS, DIAGNOSTICS, {})
        choices = {}
        for start in STARTERS:
            coverage, guided = acquisition({k: clips[k]["text"] for k in CANDIDATES},
                                           clips[start]["text"], probes[start], DIAGNOSTICS)
            choices[start] = {"keep": start, "fixed": "c", "coverage": coverage, "guided": guided}
        publish_json(folder / "choices.json", {"choices": choices, "probes": probes})
        print(f"{speaker} choices frozen", flush=True)
        anchor = embed(clips["anchor"]["path"])
        if anchor is None:
            raise ValueError("Missing independent anchor")
        results = render("target", STARTERS + CANDIDATES, LINES, {"anchor": anchor})
        publish_json(folder / "outcomes.json", results)
        print(f"{speaker} finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("speaker_model", type=Path)
    args = parser.parse_args()
    bank = args.output / "bank"
    lock(args.archive, bank, speakers=HOLDOUT, probes=DIAGNOSTICS, targets=LINES,
         protocol="retake-replacement-holdout-v1")
    validate(bank, args.output / "run", args.worker, args.models, args.speaker_model)
