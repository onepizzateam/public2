"""Summarize descriptive cross-metric audits, keeping panels separate."""
import argparse
from pathlib import Path
from benchmark_voice import read


def report(root):
    voice = read(root / "voice-bench.json")
    completion = read(root / "completion-bench.json")
    rows = voice["aggregate"]
    lines = ["# Voice benchmark audit", "",
             "Four speakers, two starters per speaker, three target texts and four references per speaker. "
             "All 48 unique target renders were scored. Alternate references are shared across starters. "
             "This is an exploratory reanalysis of existing renders with no new independent participants.",
             "", "## Reference choice", "",
             "| Policy | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |",
             "|---|---:|---:|---:|---:|---:|"]
    metrics = ["ERes", "CAM", "ResNet", "UTMOS", "DNS"]
    for policy, row in rows.items():
        lines.append(f"| {policy} | " + " | ".join(f"{row[k]:.4f}" for k in metrics) + " |")
    lines += ["", "The first three columns compare generated speech to an independent recording "
              "of the same speaker. Compare scores within a column. UTMOS predicts perceived speech "
              "quality. DNSMOS was developed for noise suppression and serves as a secondary signal. "
              "Neither provides human ratings.", "",
              "## Guided wins out of four speakers", "",
              "| Against | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |",
              "|---|---:|---:|---:|---:|---:|"]
    for baseline in ["keep", "uniform", "coverage", "fixed"]:
        counts = [sum(s["guided"][k] > s[baseline][k] + 1e-8 for s in voice["speakers"].values())
                  for k in metrics]
        lines.append(f"| {baseline} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "Ties are excluded from win counts. All speaker models may share training sources.",
              "", "## Output retry simulation", "",
              "| Policy | Zipformer WER | Deleted words | Short with wrong ending | Retries | Switches | UTMOS22 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for policy, row in completion["aggregate"].items():
        lines.append(f"| {policy} | {row['wer']:.2%} | {row['deletion_rate']:.2%} | "
                     f"{row['missing_end']:.2%} | {row['retried']:.2%} | {row['switched']:.2%} | "
                     f"{row['UTMOS']:.4f} |")
    lines += ["", "Each policy has 24 paired decisions. The uniform retry averages the two alternatives "
              "exactly for every decision. keep_retry tries the guided reference when the starter fails. "
              "guided_retry reverses that order. The other retry rows begin with the starter. "
              "Whisper tiny.en flags a candidate if its "
              "transcript is shorter than expected and its final word differs. The alternate wins "
              "only if Whisper recovers the intended last word. Zipformer scores the selected output. "
              "The ending measure uses the same rule with Zipformer transcripts. A mismatch can be "
              "an ASR error. The simulation assumes both recordings are available and charges one "
              "extra render per retry. The guard was designed after seeing errors in prior runs. "
              "This does not validate improved acquisition or establish a generalization gain.",
              "", "The JSON evidence includes per-speaker outcomes. The margin fields subtract the "
              "largest cosine to another speaker in the same four-person panel from the true cosine."]
    (root / "voice-audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
