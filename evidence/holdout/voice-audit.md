# Voice benchmark audit

Four speakers, two starters per speaker, three target texts and four references per speaker. All 48 unique target renders were scored. Alternate references are shared across starters. This is an exploratory reanalysis of existing renders with no new independent participants.

## Reference choice

| Policy | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |
|---|---:|---:|---:|---:|---:|
| keep | 0.3665 | 0.3906 | 0.3723 | 4.0235 | 3.1756 |
| fixed | 0.4303 | 0.4484 | 0.4096 | 4.0022 | 3.1305 |
| uniform | 0.4235 | 0.4467 | 0.4105 | 3.9962 | 3.1657 |
| coverage | 0.4244 | 0.4512 | 0.4090 | 3.9658 | 3.2300 |
| guided | 0.4263 | 0.4458 | 0.4084 | 3.9979 | 3.2027 |

The first three columns compare generated speech to an independent recording of the same speaker. Compare scores within a column. UTMOS predicts perceived speech quality. DNSMOS was developed for noise suppression and serves as a secondary signal. Neither provides human ratings.

## Guided wins out of four speakers

| Against | ERes2Net | CAM++ | ResNet34-LM | UTMOS22 | DNSMOS overall |
|---|---:|---:|---:|---:|---:|
| keep | 4 | 4 | 3 | 1 | 3 |
| uniform | 1 | 1 | 1 | 2 | 2 |
| coverage | 1 | 1 | 1 | 3 | 1 |
| fixed | 1 | 1 | 1 | 1 | 2 |

Ties are excluded from win counts. All speaker models may share training sources.

## Output retry simulation

| Policy | Zipformer WER | Deleted words | Short with wrong ending | Retries | Switches | UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|
| keep | 6.25% | 3.12% | 4.17% | 0.00% | 0.00% | 4.0235 |
| guided | 6.25% | 0.00% | 0.00% | 0.00% | 0.00% | 3.9979 |
| keep_retry | 4.38% | 1.25% | 0.00% | 4.17% | 4.17% | 4.0214 |
| guided_retry | 6.25% | 0.00% | 0.00% | 0.00% | 0.00% | 3.9979 |
| retry_fixed | 4.38% | 1.25% | 0.00% | 4.17% | 4.17% | 4.0214 |
| retry_coverage | 4.38% | 1.25% | 0.00% | 4.17% | 4.17% | 4.0508 |
| retry_uniform | 4.38% | 1.25% | 0.00% | 4.17% | 4.17% | 4.0361 |

Each policy has 24 paired decisions. The uniform retry averages the two alternatives exactly for every decision. keep_retry tries the guided reference when the starter fails. guided_retry reverses that order. The other retry rows begin with the starter. Whisper tiny.en flags a candidate if its transcript is shorter than expected and its final word differs. The alternate wins only if Whisper recovers the intended last word. Zipformer scores the selected output. The ending measure uses the same rule with Zipformer transcripts. A mismatch can be an ASR error. The simulation assumes both recordings are available and charges one extra render per retry. The guard was designed after seeing errors in prior runs. This does not validate improved acquisition or establish a generalization gain.

The JSON evidence includes per-speaker outcomes. The margin fields subtract the largest cosine to another speaker in the same four-person panel from the true cosine.
