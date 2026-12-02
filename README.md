# Retake voice enrollment experiment

Run from a Linux terminal with four visible CUDA GPUs, network access, and writable persistent storage. In Qualia, use a CUDA PyTorch image when available.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && bash retake.sh
```

The script pulls this repository into `.retake-remote/source`, sets up a Python 3.12 environment, caches the pinned models, and writes results under `.retake-remote/results/`. Set `RETAKE_ROOT` to use another persistent path. The default command includes setup in its 85-minute process deadline. GPU reservation billing is controlled by your provider. Release the reservation when the run finishes.

To do the downloads and install on a cheaper machine first, save the same script and run `bash retake.sh --stage-only` on the same persistent volume. The regular command then reuses the caches.

## Experiment

- Four speakers, two starts and two actual alternate takes per speaker. The runner records acquisition and routing choices before rendering three locked scoring lines.
- Qwen receives up to eight requests per generation call, across one worker per GPU. Each worker loads one model, caches reference artifacts, and splits a batch on CUDA out-of-memory. CPU scoring overlaps with generation. The default uses greedy decoding so random draws do not depend on how jobs are grouped. Override the maximum batch size with `RETAKE_BATCH_SIZE` if needed.
- There are 272 renders total. The 240 ordinary cells support the complete conditioning comparison. The 32 additional cells use the same first take with high-frequency detail removed from one conditioning input at a time. This diagnostic preserves the transcript and duration. It tests which input reacts to the perturbation and whether that response helps choose what to record next.
- The report compares the fixed enrollment rules, the split-conditioning factorial, always collecting both diagnostic responses, and selective collection against a random first diagnostic at a matched count. Diagnostic counts are simulated from the full matrix. Actual run time is logged per generation batch.
- Main outputs are `paper-results.md`, `paper-results.json`, `paired-states.csv`, and per-speaker reports. Four speakers support a fixed-panel mechanistic comparison. Population benefit and compatibility with other renderers require separate evidence.

The included [CPU results](evidence/moss/paper-results.md) cover the earlier single-reference MOSS experiment. The GPU runner uses Qwen3-TTS Base 1.7B. Batched CUDA performance and the intervention results have yet to be measured.

## Data attribution

The 20 reference WAVs in `bank/` are excerpts from LibriSpeech test-clean by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, based on LibriVox readings. They were converted to mono 16 kHz PCM. Source utterance IDs and checksums are in `bank/bank.json`. [LibriSpeech release](https://www.openslr.org/12) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
