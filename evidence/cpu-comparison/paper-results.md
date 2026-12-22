# Retake finite-panel results (moss)

Four speakers, two starting states per speaker, 3 target lines.
Each arm is averaged across states within speaker, then across speakers.

| Policy | WER | Deletion rate | Tail deletes | Reference echo flag | Likeness cosine | Extra spoken s | Extra probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 0.00 | 0.00 |
| fixed_single | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.92 | 0.00 |
| coverage_single | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.93 | 0.00 |
| guided_single | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.93 | 0.00 |
| uniform_single | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.98 | 0.00 |
| always_replace | 3.8% | 0.0% | 0.0% | 0.0% | 0.388 | 4.93 | 0.00 |
| balanced_gate | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.93 | 0.00 |
| ridge_no_gate | 5.7% | 2.3% | 4.2% | 0.0% | 0.370 | 4.93 | 0.00 |
| cross_probe_ridge | 8.0% | 4.5% | 8.3% | 0.0% | 0.388 | 4.93 | 0.00 |

## Paired WER differences in percentage points

| Contrast | Mean | 1089 | 1284 | 1995 | 1580 |
|---|---:|---:|---:|---:|---:|
| guidance_minus_coverage_single | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| cross_probe_ridge_minus_guided_single | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| cross_probe_ridge_minus_balanced_gate | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |

Negative differences favor the named guided arm. The interaction compares the guided-versus-coverage difference under split and single-source conditioning.
These are finite-panel estimates. The two states and three target lines do not supply independent speakers. Likeness is an objective proxy. Tail deletion is ASR alignment.
An echo flag means ASR matched four consecutive reference words absent from the target. This is a heuristic for reviewing possible reference leakage.

Guidance requested a different line than coverage in 0/8 states.

Target-aware oracle switched the best strictly ranked candidate across starter states for 0/4 speakers. Its mean advantage over the incumbent was 6.06 WER points. Ties never count as switches. These are retrospective diagnostics.
A native candidate beat its starter on held-out WER in 10/16 state-by-candidate comparisons. The probe gate kept the starter in 10 of those comparisons.
Of the rejected WER improvements, 8 also had no increased held-out deletion rate and lost at most 0.03 mean independent-anchor cosine.
Probe reasons among those retained starters (overlap allowed): starter similarity 9, word errors 6, deletions 1.
