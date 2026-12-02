"""Conservative development-probe policy shared by the offline runner and tests."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Probe:
    errors: int
    cosine: float | None
    failed: bool = False


@dataclass(frozen=True)
class Decision:
    replace: bool
    reason: str


def export_recovery(incumbent, challenger):
    """Suggest a per-line recovery when independent ASR detects missing words."""
    if any(
        "failure" in item or not {"words", "deletions", "errors", "cosine"} <= item.keys()
        for item in (incumbent, challenger)
    ):
        return Decision(False, "export_evidence_incomplete")
    if incumbent["words"] != challenger["words"] or incumbent["words"] <= 0:
        return Decision(False, "export_evidence_unpaired")
    if incumbent["deletions"] < 2 or 4 * incumbent["deletions"] < incumbent["words"]:
        return Decision(False, "no_severe_omission")
    before, after = incumbent["cosine"], challenger["cosine"]
    if (
        before is None or after is None or not isfinite(before) or not isfinite(after)
        or after < before - 0.03 or challenger["deletions"] != 0
        or 2 * challenger["errors"] > incumbent["errors"]
    ):
        return Decision(False, "no_clear_export_recovery")
    return Decision(True, "severe_omission_recovered_for_this_line")


def compare(incumbent, challenger, *, min_probes=2, cosine_gain=0.03):
    """Compare the same development prompts, in matching order.

    Thresholds are exploratory. Cosine is a model-specific proxy.
    """
    if len(incumbent) != len(challenger) or len(incumbent) < min_probes:
        return Decision(False, "insufficient_paired_probes")
    if any(item.failed for item in challenger):
        return Decision(False, "challenger_failed")
    if any(item.failed for item in incumbent):
        return Decision(False, "incumbent_needs_manual_review")
    for item in (*incumbent, *challenger):
        if item.cosine is None or not isfinite(item.cosine) or item.errors < 0:
            return Decision(False, "incomplete_evidence")
    deltas = [
        (after.errors - before.errors, after.cosine - before.cosine)
        for before, after in zip(incumbent, challenger, strict=True)
    ]
    if any(error > 0 or sim < -cosine_gain for error, sim in deltas):
        return Decision(False, "quality_tradeoff")
    clarity_gain = sum(error for error, _ in deltas) < 0
    consistent_resemblance = all(sim >= 0 for _, sim in deltas) and (
        sum(sim for _, sim in deltas) / len(deltas) >= cosine_gain
    )
    if clarity_gain or consistent_resemblance:
        return Decision(True, "clarity_gain" if clarity_gain else "consistent_resemblance_gain")
    return Decision(False, "no_clear_gain")
