# Voice benchmark audit

Four speakers, two starters per speaker, three target texts and four references per speaker. All 48 unique target renders were scored. Alternate references are shared across starters. This is an exploratory reanalysis of existing renders with no new independent participants.

## Reference choice

| Policy | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |
|---|---:|---:|---:|---:|---:|
| keep | 0.3877 | 0.4206 | 0.4020 | 3.9689 | 3.1352 |
| fixed | 0.4011 | 0.4523 | 0.4256 | 4.0097 | 3.1138 |
| uniform | 0.3976 | 0.4392 | 0.4158 | 4.0602 | 3.1197 |
| coverage | 0.3876 | 0.4339 | 0.3963 | 4.0109 | 3.1071 |
| guided | 0.3876 | 0.4339 | 0.3963 | 4.0109 | 3.1071 |

The first three columns compare generated speech to an independent recording of the same speaker. Compare scores within a column. UTMOS predicts perceived speech quality. DNSMOS was developed for noise suppression and serves as a secondary signal. Neither provides human ratings.

## Guided wins out of four speakers

| Against | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |
|---|---:|---:|---:|---:|---:|
| keep | 2 | 3 | 1 | 3 | 2 |
| uniform | 2 | 1 | 1 | 1 | 1 |
| coverage | 0 | 0 | 0 | 0 | 0 |
| fixed | 0 | 0 | 0 | 1 | 0 |

Ties are excluded from win counts. All speaker models may share training sources.

## Output retry simulation

| Policy | Zipformer WER | Deleted words | Short with wrong ending | Retries | Switches | UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|
| keep | 10.98% | 4.17% | 12.50% | 0.00% | 0.00% | 3.9689 |
| guided | 3.79% | 1.52% | 0.00% | 0.00% | 0.00% | 4.0109 |
| keep_retry | 7.95% | 0.76% | 4.17% | 8.33% | 8.33% | 3.9841 |
| guided_retry | 3.79% | 1.52% | 0.00% | 0.00% | 0.00% | 4.0109 |
| retry_fixed | 7.20% | 0.38% | 4.17% | 8.33% | 8.33% | 3.9810 |
| retry_coverage | 7.95% | 0.76% | 4.17% | 8.33% | 8.33% | 3.9841 |
| retry_uniform | 7.58% | 0.57% | 4.17% | 8.33% | 8.33% | 3.9873 |

Each policy has 24 paired decisions. The uniform retry averages the two alternatives exactly for every decision. keep_retry tries the guided reference when the starter fails. guided_retry reverses that order. The other retry rows begin with the starter. Whisper tiny.en flags a candidate if its transcript is shorter than expected and its final word differs. The alternate wins only if Whisper recovers the intended last word. Zipformer scores the selected output. The ending measure uses the same rule with Zipformer transcripts. A mismatch can be an ASR error. The simulation assumes both recordings are available and charges one extra render per retry. The guard was designed after seeing errors in prior runs. This does not validate improved acquisition or establish a generalization gain.

The JSON evidence includes per-speaker outcomes. The margin fields subtract the largest cosine to another speaker in the same four-person panel from the true cosine.
