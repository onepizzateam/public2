# Exploratory transfer across three panels

This analysis was designed after viewing all three panels. Each fold fits on the other two panels only. Sixteen speakers contribute equally, averaging starts within speaker. The panels differ in prompts, render batches and starter counts. This is a sensitivity analysis.

Value predicts changes in similarity and Whisper error from starter probe fidelity, probe agreement, transcript errors, starter length and candidate-minus-starter text features. It asks for the highest predicted positive similarity gain. Guarded also requires predicted non-increasing word error. The gate controls ask the same speakers with simpler choices. Paired is refit separately in each fold. Fast applies its weights with the phone repair term zeroed, requiring no generated probes at inference. Zipformer is excluded from both training targets.

Removing the probe feature changed 0/24 requests.

The q25, q50 and q75 sensitivity checks were added after seeing poor transfer of the value predictor. They ask when the mean similarity between starter and its two synthesized probes falls below the corresponding percentile in the training panels. All three are reported to expose dependence on the threshold. Counting starter states rather than speakers in calibration gives earlier panels proportionally more weight.

## all

| Rule | Similarity | Whisper WER | Zipformer WER | Ask rate |
|---|---:|---:|---:|---:|
| keep | 0.4018 | 4.49% | 7.64% | 0.00% |
| uniform | 0.3986 | 9.26% | 11.11% | 100.00% |
| fixed | 0.3956 | 10.95% | 13.45% | 100.00% |
| coverage | 0.3985 | 7.20% | 7.82% | 100.00% |
| original | 0.3982 | 7.20% | 8.76% | 100.00% |
| paired | 0.4080 | 7.95% | 7.68% | 100.00% |
| fast | 0.4080 | 7.95% | 7.68% | 100.00% |
| value | 0.3778 | 13.61% | 16.28% | 71.88% |
| guarded | 0.3714 | 13.24% | 15.56% | 53.12% |
| gate_uniform | 0.3830 | 10.11% | 13.21% | 53.12% |
| gate_coverage | 0.3860 | 8.24% | 10.56% | 53.12% |
| gate_paired | 0.3891 | 8.24% | 9.73% | 53.12% |
| q25_paired | 0.3908 | 6.99% | 8.74% | 28.12% |
| q25_coverage | 0.3941 | 6.99% | 9.57% | 28.12% |
| q25_uniform | 0.3848 | 9.49% | 11.70% | 28.12% |
| q25_fixed | 0.3748 | 11.99% | 14.15% | 28.12% |
| q50_paired | 0.4047 | 7.33% | 8.17% | 59.38% |
| q50_coverage | 0.3969 | 6.58% | 8.62% | 59.38% |
| q50_uniform | 0.3945 | 9.46% | 10.95% | 59.38% |
| q50_fixed | 0.3830 | 11.58% | 13.52% | 59.38% |
| q75_paired | 0.4068 | 7.02% | 7.70% | 71.88% |
| q75_coverage | 0.3973 | 6.26% | 7.84% | 71.88% |
| q75_uniform | 0.3952 | 9.14% | 10.48% | 71.88% |
| q75_fixed | 0.3850 | 11.26% | 13.05% | 71.88% |

## dev

| Rule | Similarity | Whisper WER | Zipformer WER | Ask rate |
|---|---:|---:|---:|---:|
| keep | 0.4034 | 7.95% | 10.98% | 0.00% |
| uniform | 0.4175 | 4.55% | 5.68% | 100.00% |
| fixed | 0.4263 | 3.79% | 3.79% | 100.00% |
| coverage | 0.4059 | 3.79% | 3.79% | 100.00% |
| original | 0.4059 | 3.79% | 3.79% | 100.00% |
| paired | 0.4249 | 6.82% | 5.30% | 100.00% |
| fast | 0.4249 | 6.82% | 5.30% | 100.00% |
| value | 0.3966 | 7.58% | 11.36% | 25.00% |
| guarded | 0.4034 | 7.95% | 10.98% | 0.00% |
| gate_uniform | 0.4034 | 7.95% | 10.98% | 0.00% |
| gate_coverage | 0.4034 | 7.95% | 10.98% | 0.00% |
| gate_paired | 0.4034 | 7.95% | 10.98% | 0.00% |
| q25_paired | 0.4034 | 7.95% | 10.98% | 0.00% |
| q25_coverage | 0.4034 | 7.95% | 10.98% | 0.00% |
| q25_uniform | 0.4034 | 7.95% | 10.98% | 0.00% |
| q25_fixed | 0.4034 | 7.95% | 10.98% | 0.00% |
| q50_paired | 0.4173 | 8.71% | 8.71% | 25.00% |
| q50_coverage | 0.3984 | 5.68% | 7.20% | 25.00% |
| q50_uniform | 0.4078 | 7.20% | 7.95% | 25.00% |
| q50_fixed | 0.3984 | 5.68% | 7.20% | 25.00% |
| q75_paired | 0.4173 | 8.71% | 8.71% | 25.00% |
| q75_coverage | 0.3984 | 5.68% | 7.20% | 25.00% |
| q75_uniform | 0.4078 | 7.20% | 7.95% | 25.00% |
| q75_fixed | 0.3984 | 5.68% | 7.20% | 25.00% |

## holdout

| Rule | Similarity | Whisper WER | Zipformer WER | Ask rate |
|---|---:|---:|---:|---:|
| keep | 0.3765 | 5.00% | 6.25% | 0.00% |
| uniform | 0.4269 | 5.00% | 3.75% | 100.00% |
| fixed | 0.4295 | 5.00% | 5.00% | 100.00% |
| coverage | 0.4282 | 5.00% | 2.50% | 100.00% |
| original | 0.4268 | 5.00% | 6.25% | 100.00% |
| paired | 0.4349 | 5.00% | 3.75% | 100.00% |
| fast | 0.4349 | 5.00% | 3.75% | 100.00% |
| value | 0.4133 | 6.88% | 8.75% | 62.50% |
| guarded | 0.3805 | 5.00% | 6.25% | 12.50% |
| gate_uniform | 0.3785 | 5.00% | 6.88% | 12.50% |
| gate_coverage | 0.3805 | 5.00% | 6.25% | 12.50% |
| gate_paired | 0.3805 | 5.00% | 6.25% | 12.50% |
| q25_paired | 0.3870 | 5.00% | 5.62% | 12.50% |
| q25_coverage | 0.3870 | 5.00% | 5.62% | 12.50% |
| q25_uniform | 0.3880 | 5.00% | 5.00% | 12.50% |
| q25_fixed | 0.3870 | 5.00% | 5.62% | 12.50% |
| q50_paired | 0.4214 | 5.62% | 5.62% | 37.50% |
| q50_coverage | 0.4214 | 5.62% | 5.62% | 37.50% |
| q50_uniform | 0.4208 | 5.62% | 5.00% | 37.50% |
| q50_fixed | 0.4159 | 5.62% | 6.88% | 37.50% |
| q75_paired | 0.4296 | 4.38% | 3.75% | 87.50% |
| q75_coverage | 0.4229 | 4.38% | 2.50% | 87.50% |
| q75_uniform | 0.4236 | 4.38% | 3.12% | 87.50% |
| q75_fixed | 0.4241 | 4.38% | 5.00% | 87.50% |

## fresh

| Rule | Similarity | Whisper WER | Zipformer WER | Ask rate |
|---|---:|---:|---:|---:|
| keep | 0.4137 | 2.50% | 6.67% | 0.00% |
| uniform | 0.3750 | 13.75% | 17.50% | 100.00% |
| fixed | 0.3633 | 17.50% | 22.50% | 100.00% |
| coverage | 0.3800 | 10.00% | 12.50% | 100.00% |
| original | 0.3800 | 10.00% | 12.50% | 100.00% |
| paired | 0.3861 | 10.00% | 10.83% | 100.00% |
| fast | 0.3861 | 10.00% | 10.83% | 100.00% |
| value | 0.3507 | 20.00% | 22.50% | 100.00% |
| guarded | 0.3507 | 20.00% | 22.50% | 100.00% |
| gate_uniform | 0.3750 | 13.75% | 17.50% | 100.00% |
| gate_coverage | 0.3800 | 10.00% | 12.50% | 100.00% |
| gate_paired | 0.3861 | 10.00% | 10.83% | 100.00% |
| q25_paired | 0.3865 | 7.50% | 9.17% | 50.00% |
| q25_coverage | 0.3931 | 7.50% | 10.83% | 50.00% |
| q25_uniform | 0.3738 | 12.50% | 15.42% | 50.00% |
| q25_fixed | 0.3545 | 17.50% | 20.00% | 50.00% |
| q50_paired | 0.3901 | 7.50% | 9.17% | 87.50% |
| q50_coverage | 0.3839 | 7.50% | 10.83% | 87.50% |
| q50_uniform | 0.3747 | 12.50% | 15.42% | 87.50% |
| q50_fixed | 0.3588 | 17.50% | 20.00% | 87.50% |
| q75_paired | 0.3901 | 7.50% | 9.17% | 87.50% |
| q75_coverage | 0.3839 | 7.50% | 10.83% | 87.50% |
| q75_uniform | 0.3747 | 12.50% | 15.42% | 87.50% |
| q75_fixed | 0.3588 | 17.50% | 20.00% | 87.50% |
