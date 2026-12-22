"""Export a paired finite-panel analysis from a complete Retake experiment."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from retake_paper_bank import SPEAKERS, TARGETS, publish_json
from run_retake_paper import CANDIDATES, CROSSED, NATIVE, STARTERS, probe_rejections
from score_retake_pilot import words


def summary(rows):
    cosines = [row["cosine"] for row in rows if row["cosine"] is not None]
    denominator = sum(row["words"] for row in rows)
    return {"wer": sum(row["errors"] for row in rows) / denominator,
            "deletion_rate": sum(row["deletions"] for row in rows) / denominator,
            "tail_rate": mean(row["tail_delete"] for row in rows),
            "cosine": mean(cosines) if cosines else None,
            "cosine_n": len(cosines), "failures": sum(row["failed"] for row in rows)}


def phrases(text):
    tokens = words(text).split()
    return {tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)}


def echo_rate(rows, reference):
    source_phrases = phrases(reference)
    return mean(bool(phrases(row.get("transcript", "")) & (source_phrases - phrases(text)))
                for row, text in zip(rows, TARGETS, strict=True))


def paired_report(reports, output):
    engine = reports[0]["engine"]
    names = ["first", "fixed_single", "coverage_single", "guided_single", "uniform_single"]
    if "cross_probe_ridge" in reports[0]["decisions"]["a"]:
        names.extend(("always_replace", "balanced_gate", "ridge_no_gate", "cross_probe_ridge"))
    if engine == "qwen":
        names += ["fixed_split", "coverage_split", "guided_split", "uniform_split"]
        names += ["coverage_split_reverse", "guided_split_reverse"]
    diagnostic_flags = {bool(report.get("diagnostic_probes")) for report in reports}
    if len(diagnostic_flags) != 1:
        raise ValueError("All speakers must run the same reference diagnostic preset.")
    has_diagnostic = diagnostic_flags.pop()
    if has_diagnostic:
        names += ["diagnostic_always", "diagnostic_selective", "diagnostic_random_matched"]
        # Average over uniform allocations of the total second-probe budget.
        # Every state gets the same probability, independent of its own response.
        second_fraction = mean(
            choices["diagnostic_selective"][2] == 4
            for report in reports for choices in report["decisions"].values()
        )
    expected = {"".join(pair) for pair in (NATIVE + CROSSED if engine == "qwen" else NATIVE)}
    panel, state_rows, warnings = {}, [], []
    for report in reports:
        speaker = report["speaker"]
        if report["engine"] != engine or report["bank_sha256"] != reports[0]["bank_sha256"]:
            raise ValueError("All reports must use one engine and locked bank.")
        if report.get("decision_protocol") != "starter-only-probes-v1":
            raise ValueError("Reports must use the starter-only probe decision protocol.")
        cells = report["targets"]
        if set(cells) != expected or any(len(rows) != len(TARGETS) for rows in cells.values()):
            raise ValueError(f"{speaker} did not complete the locked matrix.")
        if all(row["failed"] for rows in cells.values() for row in rows):
            raise ValueError(f"{speaker} has no scorable target output. Check the lane logs.")
        outcomes = {pair: {**summary(rows),
                           "reference_echo_rate": echo_rate(rows, report["clips"][pair[1]]["text"])}
                    for pair, rows in cells.items()}
        per_policy = {name: [] for name in names}
        for start in STARTERS:
            choices = report["decisions"][start]
            for name in names:
                keys = ([name.replace("uniform", f"random_{take}") for take in CANDIDATES]
                        if name.startswith("uniform") else [name])
                weights = [1 / len(keys)] * len(keys)
                if name == "diagnostic_random_matched":
                    keys = ["diagnostic_random_single", "diagnostic_random_reverse", "diagnostic_always"]
                    weights = [(1 - second_fraction) / 2] * 2 + [second_fraction]
                    if any(choices[key][2] != 2 for key in keys[:2]):
                        raise ValueError("Legacy random controls need recomputation from probes.")
                options = [choices[key] for key in keys]
                metrics = [outcomes["".join(option[1])] for option in options]

                def weighted(values):
                    terms = [(weight, value) for weight, value in zip(weights, values, strict=True)
                             if weight > 0]
                    if any(value is None for _, value in terms):
                        return None
                    return sum(weight * value for weight, value in terms)

                values = {key: weighted(row[key] for row in metrics) for key in metrics[0]}
                entry = {"speaker": speaker, "starter": start, "policy": name,
                         "requests": ",".join(option[0] or "-" for option in options),
                         "routes": ",".join("".join(option[1]) for option in options),
                         "spoken_seconds": weighted(report["clips"][option[0]]["seconds"]
                                                if option[0] else 0 for option in options),
                         "diagnostic_renders": weighted(option[2] if len(option) == 3 else 0
                                                    for option in options), **values}
                state_rows.append(entry)
                per_policy[name].append(entry)
        panel[speaker] = {
            name: {key: (mean(row[key] for row in rows)
                         if all(row[key] is not None for row in rows) else None)
                   for key in ("wer", "deletion_rate", "tail_rate", "reference_echo_rate", "cosine", "cosine_n",
                               "failures", "spoken_seconds", "diagnostic_renders")}
            for name, rows in per_policy.items()
        }
        failed_cells = sum(row["failed"] for rows in cells.values() for row in rows)
        if failed_cells:
            warnings.append(f"{speaker}: {failed_cells} target failures scored as empty transcripts.")

    aggregate = {name: {key: (mean(outcomes[name][key] for outcomes in panel.values())
                             if all(outcomes[name][key] is not None for outcomes in panel.values())
                             else None)
                        for key in panel[SPEAKERS[0]][name]} for name in names}
    contrasts = {"guidance_minus_coverage_single": {
        speaker: p["guided_single"]["wer"] - p["coverage_single"]["wer"] for speaker, p in panel.items()
    }}
    if engine == "qwen":
        contrasts["guidance_by_split_interaction"] = {
            speaker: ((p["guided_split"]["wer"] - p["coverage_split"]["wer"])
                      - (p["guided_single"]["wer"] - p["coverage_single"]["wer"]))
            for speaker, p in panel.items()
        }
        contrasts["full_minus_coverage_split"] = {
            speaker: p["guided_split"]["wer"] - p["coverage_split"]["wer"] for speaker, p in panel.items()
        }
    if "cross_probe_ridge" in names:
        for control in ("guided_single", "balanced_gate"):
            contrasts[f"cross_probe_ridge_minus_{control}"] = {
                speaker: p["cross_probe_ridge"]["wer"] - p[control]["wer"]
                for speaker, p in panel.items()
            }
    if has_diagnostic:
        contrasts["selective_minus_random_matched"] = {
            speaker: p["diagnostic_selective"]["wer"] - p["diagnostic_random_matched"]["wer"]
            for speaker, p in panel.items()
        }
    locked = {"engine": engine, "bank_sha256": reports[0]["bank_sha256"],
              "speaker_count": len(reports), "target_lines": len(TARGETS),
              "aggregate": aggregate, "speaker_results": panel, "wer_contrasts": contrasts,
              "guided_request_differs_from_coverage": sum(
                  choices["guided_single"][0] != choices["coverage_single"][0]
                  for report in reports for choices in report["decisions"].values()),
              "target_oracle": oracle_summary(reports, engine),
              "native_probe_diagnostic": {report["speaker"]: native_diagnostic(report)
                                          for report in reports},
              "notes": warnings}
    if engine == "qwen":
        locked["conditioning_factorial"] = {report["speaker"]: factorial(report)
                                             for report in reports}
    output.mkdir(parents=True, exist_ok=True)
    publish_json(output / "paper-results.json", locked)
    with (output / "paired-states.csv").open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=state_rows[0])
        writer.writeheader()
        writer.writerows(state_rows)
    lines = [f"# Retake finite-panel results ({engine})", "",
             f"Four speakers, two starting states per speaker, {len(TARGETS)} target lines.",
             "Each arm is averaged across states within speaker, then across speakers.",
             "", "| Policy | WER | Deletion rate | Tail deletes | Reference echo flag | Likeness cosine | Extra spoken s | Extra probes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, vals in aggregate.items():
        cosine = "missing" if vals["cosine"] is None else f"{vals['cosine']:.3f}"
        lines.append(f"| {name} | {vals['wer']:.1%} | {vals['deletion_rate']:.1%} | "
                     f"{vals['tail_rate']:.1%} | {vals['reference_echo_rate']:.1%} | "
                     f"{cosine} | {vals['spoken_seconds']:.2f} | {vals['diagnostic_renders']:.2f} |")
    lines += ["", "## Paired WER differences in percentage points", "",
              "| Contrast | Mean | " + " | ".join(SPEAKERS) + " |",
              "|---|---:|" + "---:|" * len(SPEAKERS)]
    for name, values in contrasts.items():
        cells = [mean(values.values()), *(values[speaker] for speaker in SPEAKERS)]
        lines.append(f"| {name} | " + " | ".join(f"{100 * cell:+.2f}" for cell in cells) + " |")
    diagnostic = locked["native_probe_diagnostic"]
    n_better = sum(item["target_better"] for item in diagnostic.values())
    n_retained = sum(item["target_better_but_retained_starter"] for item in diagnostic.values())
    n_safe = sum(item["retained_despite_heldout_guardrails"] for item in diagnostic.values())
    reasons = Counter()
    for item in diagnostic.values():
        reasons.update(item["rejection_reasons"])
    lines += ["", "Negative differences favor the named guided arm. The interaction compares "
              "the guided-versus-coverage difference under split and single-source conditioning.",
              "These are finite-panel estimates. The two states and three target lines do not supply "
              "independent speakers. Likeness is an objective proxy. Tail deletion is ASR alignment.",
              "An echo flag means ASR matched four consecutive reference words absent from "
              "the target. This is a heuristic for reviewing possible reference leakage.",
              "", f"Guidance requested a different line than coverage in "
              f"{locked['guided_request_differs_from_coverage']}/{len(SPEAKERS) * len(STARTERS)} states.",
              "", f"Target-aware oracle switched the best strictly ranked candidate across starter states "
              f"for {locked['target_oracle']['candidate_switch_speakers']}/{len(SPEAKERS)} speakers. "
              f"Its mean advantage over the incumbent was "
              f"{100 * mean(locked['target_oracle']['wer_improvement'].values()):.2f} WER points. "
              "Ties never count as switches. These are retrospective diagnostics.",
              f"A native candidate beat its starter on held-out WER in {n_better}/16 state-by-candidate "
              f"comparisons. The probe gate kept the starter in {n_retained} of those comparisons.",
              f"Of the rejected WER improvements, {n_safe} also had no increased held-out deletion "
              "rate and lost at most 0.03 mean independent-anchor cosine.",
              "Probe reasons among those retained starters (overlap allowed): "
              + (", ".join(f"{name.replace('_', ' ')} {count}"
                           for name, count in reasons.most_common()) or "none") + ".",
              *warnings]
    if engine == "qwen":
        lines.extend(("", "## Forced conditioning intervention", "",
                      "Each candidate was rendered in all four source combinations. These contrasts "
                      "use every state and candidate regardless of what the policy accepted.", "",
                      "| Contrast | WER change (pp) | Deletion change (pp) | Cosine change |",
                      "|---|---:|---:|---:|"))
        rows = locked["conditioning_factorial"]
        for name in ("embedding", "codec_text", "interaction"):
            changes = []
            for metric, scale in (("wer", 100), ("deletion_rate", 100), ("cosine", 1)):
                values = [item[metric][name] for item in rows.values()]
                changes.append("missing" if None in values else f"{scale * mean(values):+.3f}")
            lines.append(f"| {name} | " + " | ".join(changes) + " |")
    (output / "paper-results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "paper-results.md")


def oracle_summary(reports, engine):
    switches, improvements = {}, {}
    for report in reports:
        outcomes = report["targets"]
        preferences, gains = [], []
        for start in STARTERS:
            def wer(take):
                options = (take + take, start + start)
                if engine == "qwen":
                    options += (start + take, take + start)
                return min(summary(outcomes[key])["wer"] for key in options)
            c, d = (wer(take) for take in CANDIDATES)
            preferences.append((c > d) - (c < d))
            gains.append(summary(outcomes[start + start])["wer"] - min(c, d))
        switches[report["speaker"]] = preferences[0] * preferences[1] == -1
        improvements[report["speaker"]] = mean(gains)
    return {"candidate_switch_speakers": sum(switches.values()), "switches": switches,
            "wer_improvement": improvements}


def native_diagnostic(report):
    better = retained = heldout_guardrails = 0
    reasons = Counter()
    for start in STARTERS:
        for take in CANDIDATES:
            old = summary(report["targets"][start + start])
            new = summary(report["targets"][take + take])
            if new["wer"] < old["wer"]:
                better += 1
                _, route = report["decisions"][start][f"random_{take}_single"]
                if "".join(route) == start + start:
                    retained += 1
                    heldout_guardrails += (
                        new["deletion_rate"] <= old["deletion_rate"]
                        and new["cosine_n"] == old["cosine_n"] == len(TARGETS)
                        and new["cosine"] >= old["cosine"] - 0.03
                    )
                    reasons.update(probe_rejections(report["probes"][take + take],
                                                    report["probes"][start + start], start)
                                   or {"tie_break"})
    return {"target_better": better, "target_better_but_retained_starter": retained,
            "retained_despite_heldout_guardrails": heldout_guardrails,
            "rejection_reasons": dict(sorted(reasons.items()))}


def factorial(report):
    """Apply the 2 × 2 estimator per candidate, then average inside the speaker."""
    outcomes = {pair: summary(rows) for pair, rows in report["targets"].items()}
    result = {}
    for metric in ("wer", "deletion_rate", "cosine"):
        effects = []
        for start in STARTERS:
            for candidate in CANDIDATES:
                old, new_embedding, new_context, both = (
                    outcomes[pair][metric] for pair in
                    (start + start, candidate + start, start + candidate, candidate + candidate)
                )
                if None in (old, new_embedding, new_context, both):
                    continue
                effects.append({
                    "embedding": ((new_embedding - old) + (both - new_context)) / 2,
                    "codec_text": ((new_context - old) + (both - new_embedding)) / 2,
                    "interaction": both - new_embedding - new_context + old,
                })
        result[metric] = {name: (mean(row[name] for row in effects) if len(effects) == 4 else None)
                          for name in ("embedding", "codec_text", "interaction")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = [json.loads((args.run / speaker / "report.json").read_text(encoding="utf-8"))
               for speaker in SPEAKERS]
    if tuple(report["speaker"] for report in reports) != SPEAKERS:
        parser.error("Unexpected speaker assignment.")
    paired_report(reports, args.output)
