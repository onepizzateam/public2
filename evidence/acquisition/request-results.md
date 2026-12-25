# CPU sentence acquisition on eight new voices

The locked primary contrast compares the paired predictor against random acquisition. Uniform averages both alternatives exactly. One independent unit per speaker. Each speaker has one starter, two diagnostic sentences, two possible reads, two new scoring sentences and a separate real anchor. All policies reuse the same 48 target renders.

| Policy | Mean cosine | ERes2Net | CAM++ | ResNet34 | Whisper WER | Zipformer WER | Added seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| keep | 0.4137 | 0.3987 | 0.4452 | 0.3972 | 2.50% | 6.67% | 0.00 |
| fixed | 0.3633 | 0.3329 | 0.3982 | 0.3589 | 17.50% | 22.50% | 5.03 |
| coverage | 0.3800 | 0.3466 | 0.4187 | 0.3746 | 10.00% | 12.50% | 5.06 |
| original | 0.3800 | 0.3466 | 0.4187 | 0.3746 | 10.00% | 12.50% | 5.06 |
| phone_coverage | 0.3800 | 0.3466 | 0.4187 | 0.3746 | 10.00% | 12.50% | 5.06 |
| repair | 0.3436 | 0.3154 | 0.3787 | 0.3368 | 15.83% | 16.67% | 5.06 |
| voiced_gain | 0.3587 | 0.3297 | 0.3975 | 0.3490 | 13.33% | 17.50% | 5.12 |
| paired | 0.3861 | 0.3483 | 0.4313 | 0.3788 | 10.00% | 10.83% | 5.06 |
| swapped | 0.3839 | 0.3446 | 0.4290 | 0.3780 | 14.17% | 15.83% | 5.06 |
| no_errors | 0.3861 | 0.3483 | 0.4313 | 0.3788 | 10.00% | 10.83% | 5.06 |
| uniform | 0.3750 | 0.3416 | 0.4150 | 0.3683 | 13.75% | 17.50% | 5.06 |

Paired minus uniform was +0.01115 with exact two-sided sign-flip p = 0.4531. Whisper guardrail passed. The locked success criterion was not met. The test assumes exchangeable signs under the null. No secondary contrast is confirmatory.

| Paired compared with | Mean difference | Wins | Ties |
|---|---:|---:|---:|
| keep | -0.02758 | 3 | 0 |
| fixed | +0.02283 | 4 | 2 |
| coverage | +0.00616 | 2 | 5 |
| original | +0.00616 | 2 | 5 |
| phone_coverage | +0.00616 | 2 | 5 |
| repair | +0.04249 | 4 | 4 |
| voiced_gain | +0.02740 | 3 | 4 |
| swapped | +0.00227 | 1 | 7 |
| no_errors | +0.00000 | 0 | 8 |
| uniform | +0.01115 | 5 | 0 |

## What changed the request?

- original differed from paired on 3/8 speakers.
- phone_coverage differed from paired on 3/8 speakers.
- repair differed from paired on 4/8 speakers.
- voiced_gain differed from paired on 4/8 speakers.
- no_errors differed from paired on 0/8 speakers.
- swapped differed from paired on 1/8 speakers.

## Separate exploratory comparisons

These decisions were saved during rendering before outcome scoring. The acoustic policy weights training examples by starter acoustics. Pooled removes that weighting. Active asks only after a phone substitution or deletion and chooses the repair line. Same-gate controls ask the same users. The budget control averages random assignments of the same number of requests. Actual durations may differ.

| Method | Mean cosine | Whisper WER | Zipformer WER | Added seconds |
|---|---:|---:|---:|---:|
| acoustic | 0.3591 | 15.83% | 17.50% | 5.05 |
| pooled | 0.3591 | 15.83% | 17.50% | 5.05 |
| active | 0.3568 | 13.33% | 15.00% | 2.43 |
| same_gate_uniform | 0.3738 | 12.50% | 15.42% | 2.43 |
| same_gate_fixed | 0.3545 | 17.50% | 20.00% | 2.43 |
| same_budget_random | 0.3943 | 8.12% | 12.08% | 2.53 |

Median warm request time was 1.52 ms, excluding two synthesis probes and ASR. Fixed, character coverage, phone coverage and voiced gain can all skip the probes. The swapped condition substitutes the next speaker's starter and diagnostic transcript. The no_errors condition assumes perfectly recognized probes. This evaluates requests among archived, matched utterances on one English corpus and one frozen synthesizer. Actual response behavior, human preference and other languages remain untested.
