# Does the preferred read persist across targets?

Each of 18 CMU Arctic speakers supplies the same five scripts. The two candidate reads condition two MOSS outputs each. We compare the first output against one real anchor and the second against another. Candidate advantage means mean cosine for C minus D across ERes2Net, CAM++ and ResNet34. Speaker is the unit of analysis.

Contrast correlation **0.370** (one-sided permutation p = 0.06536). The better read agreed across both target and anchor changes for 10/18 speakers.

| Policy | C selections | Second-target similarity | Zipformer WER | Read seconds |
|---|---:|---:|---:|---:|
| fixed_c | 18 | 0.4408 | 10.19% | 3.85 |
| fixed_d | 0 | 0.4209 | 10.19% | 3.52 |
| uniform | 9 | 0.4309 | 10.19% | 3.68 |
| frozen | 18 | 0.4408 | 10.19% | 3.85 |
| training_mean | 0 | 0.4209 | 10.19% | 3.52 |
| kernel | 0 | 0.4209 | 10.19% | 3.52 |
| diagnostic_oracle | 8 | 0.4460 | 9.26% | 3.70 |

The starter kernel changed 0/18 choices relative to the training mean. Mean gain +0.00000 (secondary one-sided permutation p = 0.56521).

The training mean and kernel use target 1 labels from the other 17 speakers only. The kernel regresses the signed candidate advantage on starter ERes2Net cosine with unit ridge penalty and a training-fold intercept. The diagnostic oracle uses the same speaker’s target 1 contrast. It needs both recordings and cannot select an unread line. Uniform is an exact expectation. WER and duration are exploratory.

Both tests use 99,999 permutations and seed 1234. The primary shuffles second-target contrasts across speakers. The secondary shuffles starter identity relative to paired outcomes and recomputes all folds. They assume speaker exchangeability. The same two candidate recordings recur across targets. Stable effects can reflect individual take quality, duration or recording conditions. This design cannot separate those from speaker-by-text interactions. The corpus, candidate pair and synthesizer are fixed.
