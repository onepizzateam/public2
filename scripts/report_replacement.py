"""Analyze the locked CPU holdout without reading candidate audio."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean, median

from report_retake_paper import summary
from retake_paper_bank import publish_json
from run_retake_paper import CANDIDATES, STARTERS, acquisition
from score_retake_pilot import sha256, words
from validate_replacement import DIAGNOSTICS, HOLDOUT, LINES


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def average(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def elapsed(row):
    match = re.search(r"\belapsed_ms=(\d+)", row["timing"])
    if match is None:
        raise ValueError("Missing renderer timing")
    return int(match[1]) / 1000


def analyze(root):
    run = root / "run"
    protocol = read_json(run / "protocol.json")
    bank = root / "bank/bank.json"
    if (sha256(bank) != protocol["bank_sha256"] or tuple(protocol["speakers"]) != HOLDOUT
            or tuple(protocol["targets"]) != LINES or tuple(protocol["probes"]) != DIAGNOSTICS):
        raise ValueError("Protocol mismatch")
    clips = read_json(bank)["speakers"]
    speakers = {}
    choices = {}
    probe_seconds = []
    cold = []
    warm = []
    ratios = []
    hindsight = {}
    errors_by_line = [0] * len(LINES)
    for speaker in HOLDOUT:
        folder = run / speaker
        decision = read_json(folder / "choices.json")
        assignments = decision["choices"]
        if set(decision["probes"]) != set(STARTERS):
            raise ValueError("Missing starting probe")
        for start in STARTERS:
            probes = decision["probes"][start]
            if len(probes) != len(DIAGNOSTICS) or any(row["failed"] for row in probes):
                raise ValueError("Invalid probe matrix")
            for i, row in enumerate(probes):
                if sha256(folder / f"probe-{start}-{i}.wav") != row["sha256"]:
                    raise ValueError("Probe audio differs from score record")
            coverage, guided = acquisition({k: clips[speaker][k]["text"] for k in CANDIDATES},
                                           clips[speaker][start]["text"], probes, DIAGNOSTICS)
            if assignments[start] != dict(keep=start, fixed="c", coverage=coverage, guided=guided):
                raise ValueError("Frozen decision differs from replay")
            probe_seconds.append(sum(map(elapsed, probes)))
        cells = read_json(folder / "outcomes.json")
        if set(cells) != set(STARTERS + CANDIDATES) or set(assignments) != set(STARTERS):
            raise ValueError("Missing reference or starting condition")
        by_source = {}
        for key, rows in cells.items():
            for index, (row, text) in enumerate(zip(rows, LINES, strict=True)):
                if row["failed"] or row["cosine"] is None or row["words"] != len(words(text).split()):
                    raise ValueError(f"Invalid outcome for {speaker} / {key}")
                if sha256(folder / f"target-{key}-{index}.wav") != row["sha256"]:
                    raise ValueError("Target audio differs from score record")
                errors_by_line[index] += row["errors"]
                bucket = cold if key == STARTERS[0] and index == 0 else warm
                bucket.append(elapsed(row))
                if bucket is warm:
                    frames, rate = (int(re.search(fr"\b{field}=(\d+)", row["timing"])[1])
                                    for field in ("audio_frames", "sample_rate"))
                    ratios.append(elapsed(row) * rate / frames)
            by_source[key] = {**summary(rows), "extra_s": clips[speaker][key]["seconds"]
                              if key in CANDIDATES else 0.0}
        policies = {}
        for name in ("keep", "fixed", "coverage", "guided"):
            selected = [assignments[start][name] for start in STARTERS]
            if name == "keep" and selected != list(STARTERS):
                raise ValueError("Invalid starter assignment")
            if name != "keep" and not set(selected) <= set(CANDIDATES):
                raise ValueError("Invalid alternate assignment")
            policies[name] = average([by_source[key] for key in selected])
        policies["uniform"] = average([by_source[key] for key in CANDIDATES])
        hindsight[speaker] = min(by_source[k]["wer"] for k in CANDIDATES)
        speakers[speaker] = policies
        choices[speaker] = assignments

    aggregate = {name: average([policies[name] for policies in speakers.values()])
                 for name in ("keep", "fixed", "coverage", "uniform", "guided")}
    changes = {name: {speaker: rows["guided"]["wer"] - rows[name]["wer"]
                      for speaker, rows in speakers.items()} for name in aggregate if name != "guided"}
    switches = sum(state["guided"] != state["coverage"]
                   for assignment in choices.values() for state in assignment.values())
    leave_one_out = {speaker: mean(value for other, value in changes["keep"].items() if speaker != other)
                     for speaker in speakers}
    times = {"median_two_probe_seconds": median(probe_seconds), "median_warm_rtf": median(ratios),
             "median_first_target_seconds": median(cold), "median_later_target_seconds": median(warm)}
    result = {"protocol": protocol, "aggregate": aggregate, "speakers": speakers,
              "choices": choices, "wer_changes": changes, "guidance_changed_request": switches,
              "renderer_timing": times, "primary_mean_excluding_speaker": leave_one_out,
              "post_hoc_best_alternate_wer": hindsight}
    result["unique_render_errors_by_line"] = errors_by_line
    publish_json(root / "holdout.json", result)
    lines = ["# CPU replacement on held-out voices", "",
             "Four LibriSpeech test-clean speakers, two starting states each, two candidate reads, "
             "two probes per starter and three scoring lines per reference. All 64 renders are paired "
             "by speaker and text where applicable. The independent unit is the speaker.", "",
             "| Policy | WER | Deletions | Terminal deletion | Anchor cosine | Added speech (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for policy, row in aggregate.items():
        lines.append(f"| {policy} | {row['wer']:.2%} | {row['deletion_rate']:.2%} | "
                     f"{row['tail_rate']:.2%} | {row['cosine']:.4f} | {row['extra_s']:.2f} |")
    lines += ["", "## Guided replacement minus each control in WER percentage points", "",
              "| Control | " + " | ".join(HOLDOUT) + " | Mean |",
              "|---|" + "---:|" * (len(HOLDOUT) + 1)]
    for control, scores in changes.items():
        values = [*scores.values(), mean(scores.values())]
        lines.append(f"| {control} | " + " | ".join(f"{value * 100:+.2f}" for value in values) + " |")
    lines += ["", "The primary comparison is against keeping the starter. Negative values favor replacement. "
              "Fixed uses candidate C. Uniform averages both candidates exactly. Coverage selects the "
              "most new within-word character trigrams. Guidance weights overlaps with weak probe texts.",
              "", f"Guidance changed the coverage request in {switches}/8 states. Added speech counts "
              "the requested clip duration. It excludes setup, synthesis latency and human response time.",
              "", f"Leaving out one speaker at a time moves the primary difference from "
              f"{100 * min(leave_one_out.values()):+.2f} to {100 * max(leave_one_out.values()):+.2f} "
              "percentage points. This range measures sensitivity to the speaker mix.",
              "", f"With hindsight, choosing the better alternate per speaker on these same scoring "
              f"lines would yield {mean(hindsight.values()):.2%} WER. This optimistic post hoc bound "
              "applies only to forced replacement within the two available alternatives.",
              "", "## Errors by sentence", "",
              "These counts include each reference once per speaker, independent of policy.", ""]
    lines.extend(f"- {count} word errors across 16 renders of “{line}”"
                 for count, line in zip(errors_by_line, LINES, strict=True))
    lines += [
              "", "## CPU cost", "",
              f"The two starter probes took a median {median(probe_seconds):.2f} seconds per state. "
              f"The first scoring render of each batch took a median {median(cold):.2f} seconds "
              f"including setup. Later scoring renders took a median {median(warm):.2f} seconds. "
              f"Median later render time per second of output was {median(ratios):.2f} seconds. "
              "These worker timings exclude offline evaluation. Half the starter states share an "
              "already loaded model. The fixed and coverage rules can skip synthesis probes.",
              "", "The policy sees only the starter probe results and candidate texts when selecting. "
              "Each speaker’s decisions were saved before scoring renders. The scorer uses Whisper tiny.en "
              "and ERes2Net. These are proxy metrics on prerecorded speech from a single corpus."]
    (root / "holdout.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
