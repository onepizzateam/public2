"""Train a tiny, speaker-held-out selector from paired CPU synthesis probes."""

import argparse
import json
from pathlib import Path

import numpy as np

from retake_paper_bank import SPEAKERS, publish_json
from run_retake_paper import CANDIDATES, STARTERS, SPEAKER_SHA, load_bank
from score_retake_pilot import scorer, sha256


def pair_features(rows, start, take):
    # Each output is compared with both available enrollment recordings.
    def features(source):
        row = rows[source]
        own, other = row["similarities"][start], row["similarities"][take]
        return np.array([row["errors"] / row["words"], row["deletions"] / row["words"],
                         (own + other) / 2, abs(own - other)])
    return features(take) - features(start)


def fit(panels):
    # Learn whether an improvement on one line survives on the other line.
    # No intercept so reversing the pair reverses its predicted change.
    x, y = [], []
    for probes in panels:
        for start in STARTERS:
            for take in CANDIDATES:
                left, right = [pair_features(rows, start, take) for rows in probes]
                x.extend((left, right))
                y.extend((right[0], left[0]))
    x = np.asarray(x)
    scale = np.maximum(np.sqrt(np.mean(x ** 2, axis=0)), 1e-6)
    x = x / scale
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y) / scale


def read_probes(folder, clips, embed, bank_hash):
    record = json.loads((folder / "decisions.json").read_text(encoding="utf-8"))
    if record["bank_sha256"] != bank_hash or record["engine"] != "moss":
        raise ValueError("Expected the same MOSS recording bank in every fold.")
    refs = {key: embed(clips[key]["path"]) for key in STARTERS + CANDIDATES}
    probes = [{}, {}]
    for key in refs:
        for index, row in enumerate(record["probes"][key * 2]):
            wav = folder / f"probe-{key}{key}-{index}.wav"
            if row["failed"] or sha256(wav) != row["wav_sha256"]:
                raise ValueError(f"Missing or altered probe {wav}")
            vector = embed(wav)
            if vector is None or any(ref is None for ref in refs.values()):
                raise ValueError(f"Unscorable voice reference in {folder}")
            row["similarities"] = {name: float(vector @ ref) for name, ref in refs.items()}
            probes[index][key] = row
    return probes, record["decisions"]


def freeze(panels, decisions):
    folds = {}
    for speaker, probes in panels.items():
        train = [key for key in panels if key != speaker]
        weights = fit([panels[key] for key in train])
        choices = {}
        for start in STARTERS:
            take = decisions[speaker][start]["guided_single"][0]
            delta = np.mean([pair_features(rows, start, take) for rows in probes], axis=0)
            safe = delta[1] <= 0 and delta[2] >= -0.03
            choices[start] = {}
            raw = take if weights @ delta < 0 else start
            choices[start]["ridge_no_gate"] = [take, [raw, raw]]
            choices[start]["always_replace"] = [take, [take, take]]
            for name, predicted in (("balanced_gate", delta[0]), ("cross_probe_ridge", weights @ delta)):
                selected = take if safe and predicted < 0 else start
                choices[start][name] = [take, [selected, selected]]
        folds[speaker] = {"train": train, "weights": weights.tolist(), "choices": choices}
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("speaker_model", type=Path)
    args = parser.parse_args()
    bank = load_bank(args.bank)
    if sha256(args.speaker_model) != SPEAKER_SHA:
        parser.error("Unexpected speaker encoder")
    embed = scorer(args.speaker_model)
    panels, decisions = {}, {}
    for speaker in SPEAKERS:
        panels[speaker], decisions[speaker] = read_probes(
            args.run / speaker, bank[speaker], embed, sha256(args.bank))
    folds = freeze(panels, decisions)
    publish_json(args.run / "cpu-folds.json", folds)
    from report_retake_paper import paired_report
    reports = []
    for speaker in SPEAKERS:
        report = json.loads((args.run / speaker / "report.json").read_text(encoding="utf-8"))
        if report["speaker"] != speaker or report["decisions"] != decisions[speaker]:
            raise ValueError("Run and frozen choices disagree")
        for start in STARTERS:
            report["decisions"][start].update(folds[speaker]["choices"][start])
        reports.append(report)
    paired_report(reports, args.run / "cpu-comparison")


if __name__ == "__main__":
    main()
