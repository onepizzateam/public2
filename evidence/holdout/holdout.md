# CPU replacement on held-out voices

Four LibriSpeech test-clean speakers, two starting states each, two candidate reads, two probes per starter and three scoring lines per reference. All 64 renders are paired by speaker and text where applicable. The independent unit is the speaker.

| Policy | WER | Deletions | Terminal deletion | Anchor cosine | Added speech (s) |
|---|---:|---:|---:|---:|---:|
| keep | 5.00% | 1.88% | 4.17% | 0.3665 | 0.00 |
| fixed | 5.00% | 0.00% | 0.00% | 0.4303 | 4.72 |
| coverage | 5.00% | 0.00% | 0.00% | 0.4244 | 4.83 |
| uniform | 5.00% | 0.00% | 0.00% | 0.4235 | 4.83 |
| guided | 5.00% | 0.00% | 0.00% | 0.4263 | 4.82 |

## Guided replacement minus each control in WER percentage points

| Control | 61 | 237 | 260 | 5683 | Mean |
|---|---:|---:|---:|---:|---:|
| keep | +2.50 | +2.50 | +2.50 | -7.50 | +0.00 |
| fixed | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| coverage | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| uniform | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |

The primary comparison is against keeping the starter. Negative values favor replacement. Fixed uses candidate C. Uniform averages both candidates exactly. Coverage selects the most new within-word character trigrams. Guidance weights overlaps with weak probe texts.

Guidance changed the coverage request in 5/8 states. Added speech counts the requested clip duration. It excludes setup, synthesis latency and human response time.

Leaving out one speaker at a time moves the primary difference from -0.83 to +2.50 percentage points. This range measures sensitivity to the speaker mix.

With hindsight, choosing the better alternate per speaker on these same scoring lines would yield 5.00% WER. This optimistic post hoc bound applies only to forced replacement within the two available alternatives.

## Errors by sentence

These counts include each reference once per speaker, independent of policy.

- 0 word errors across 16 renders of “Please leave the parcel inside the porch.”
- 0 word errors across 16 renders of “She never said the ticket was free.”
- 16 word errors across 16 renders of “We changed trains just after midnight.”

## CPU cost

The two starter probes took a median 20.86 seconds per state. The first scoring render of each batch took a median 28.32 seconds including setup. Later scoring renders took a median 7.96 seconds. Median later render time per second of output was 2.58 seconds. These worker timings exclude offline evaluation. Half the starter states share an already loaded model. The fixed and coverage rules can skip synthesis probes.

The policy sees only the starter probe results and candidate texts when selecting. Each speaker’s decisions were saved before scoring renders. The scorer uses Whisper tiny.en and ERes2Net. These are proxy metrics on prerecorded speech from a single corpus.
