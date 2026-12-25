# Conditional backup acquisition

Exploratory replay after the three panels were scored. The starter remains available. Whisper triggers a backup when an output is short and the final word differs. The selected recording is requested at most once per starter and reused for flagged lines. Only an alternate that recovers the expected last word replaces the original. All backup rules have identical opportunities. A ranking is computed from enrollment information only, excluding target outcomes. Paired is trained on the other two panels.

Zipformer scores independently. Whisper WER is selection-biased. ERes2Net is a single similarity metric available for each output across all panels. Speakers are equally weighted after averaging starting states. Ask rate depends on how many lines were tested. An observed cost of zero for unflagged sessions assumes lazy evaluation of the request model. This replay excludes the time spent obtaining and processing a backup.

## all

| Requester | ERes2Net | Whisper WER | Zipformer WER | Ask rate | Switched lines |
|---|---:|---:|---:|---:|---:|
| keep | 0.3879 | 4.49% | 7.64% | 0.00% | 0.00% |
| uniform | 0.3895 | 3.32% | 6.32% | 9.38% | 3.12% |
| fixed | 0.3889 | 3.23% | 6.23% | 9.38% | 3.12% |
| coverage | 0.3879 | 3.23% | 6.42% | 9.38% | 3.12% |
| original | 0.3878 | 3.23% | 6.42% | 9.38% | 3.12% |
| paired | 0.3901 | 3.42% | 6.42% | 9.38% | 3.12% |
| fast | 0.3901 | 3.42% | 6.42% | 9.38% | 3.12% |

## dev

| Requester | ERes2Net | Whisper WER | Zipformer WER | Ask rate | Switched lines |
|---|---:|---:|---:|---:|---:|
| keep | 0.3877 | 7.95% | 10.98% | 0.00% | 0.00% |
| uniform | 0.3973 | 4.55% | 7.58% | 25.00% | 8.33% |
| fixed | 0.3950 | 4.17% | 7.20% | 25.00% | 8.33% |
| coverage | 0.3908 | 4.17% | 7.95% | 25.00% | 8.33% |
| original | 0.3908 | 4.17% | 7.95% | 25.00% | 8.33% |
| paired | 0.3996 | 4.92% | 7.95% | 25.00% | 8.33% |
| fast | 0.3996 | 4.92% | 7.95% | 25.00% | 8.33% |

## holdout

| Requester | ERes2Net | Whisper WER | Zipformer WER | Ask rate | Switched lines |
|---|---:|---:|---:|---:|---:|
| keep | 0.3665 | 5.00% | 6.25% | 0.00% | 0.00% |
| uniform | 0.3633 | 3.75% | 4.38% | 12.50% | 4.17% |
| fixed | 0.3631 | 3.75% | 4.38% | 12.50% | 4.17% |
| coverage | 0.3635 | 3.75% | 4.38% | 12.50% | 4.17% |
| original | 0.3631 | 3.75% | 4.38% | 12.50% | 4.17% |
| paired | 0.3631 | 3.75% | 4.38% | 12.50% | 4.17% |
| fast | 0.3631 | 3.75% | 4.38% | 12.50% | 4.17% |

## fresh

| Requester | ERes2Net | Whisper WER | Zipformer WER | Ask rate | Switched lines |
|---|---:|---:|---:|---:|---:|
| keep | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| uniform | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| fixed | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| coverage | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| original | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| paired | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
| fast | 0.3987 | 2.50% | 6.67% | 0.00% | 0.00% |
