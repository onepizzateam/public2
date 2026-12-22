# Retake voice enrollment experiment

The default Linux command builds the Rust MOSS-TTS-Nano worker and runs the CPU experiment. It uses ONNX Runtime, CPU int8 Whisper and ERes2Net. Use a CPU machine with Git, curl, writable storage, a C/C++ toolchain, pkg-config and OpenSSL development headers. On Debian or Ubuntu, the script can install missing build prerequisites when run as root.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && bash retake.sh
```

The script pulls this repository into `.retake-remote/source`, sets up a Python 3.12 environment, caches the pinned models, and writes results under `.retake-remote/results/`. Set `RETAKE_ROOT` to use another persistent path. Use `bash retake.sh --stage-only` to cache CPU assets. Set `RETAKE_WORKER` to reuse an existing compatible worker binary. A previously downloaded GPU-only bootstrap must be downloaded again.

## CPU training experiment

The Rust worker batches eight probes and twelve scoring renders per speaker in separate phases, sharing one model load per batch. Each phase groups jobs by reference. Across four speakers this costs 80 renders. The postprocessor reads only the probe WAVs and frozen decisions to train a four-coefficient ridge selector. It compares the generated voice against both available takes, with the independent scoring anchor excluded. Features are paired differences in word error rate, deletion rate, mean resemblance and disagreement between the two resemblance scores. The training target is the change in error rate on a different probe line. Each fold trains on three speakers, then selects for the fourth. The TTS model stays frozen.

Find coefficients and choices in `cpu-folds.json` and the comparison in `cpu-comparison/paper-results.md`. The acquisition rule is shared across replacement arms. Comparing forced replacement, the original gate, the symmetric gate, and the learned selector with and without the gate isolates post-capture selection. It does not establish a gain from generating a new sentence. The single-reference CPU engine uses real alternate recordings. The split-input perturbation is specific to Qwen.

### What motivated the design

[Pocket TTS](https://kyutai.org/pocket-tts/) and [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) demonstrate CPU-scale cloning. [ONNX Runtime threading guidance](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) motivates measuring contention before spawning additional renderer processes. The current CPU batch is sequential with model reuse. [Turetzky and Adi](https://arxiv.org/abs/2610.40372) already train reference rankers on synthesis outcomes. The candidate contribution here is predicting paired improvement across probes while controlling first-take bias at fixed recording cost. [CuteTTS](https://arxiv.org/abs/2608.08638) studies decoder distillation, a separate speed comparison that would require its own trained decoder.

The [CPU comparison](evidence/cpu-comparison/paper-results.md) reuses 80 MOSS outputs from the same four-speaker panel that motivated the change. This is exploratory, even with speaker-held-out training. A confirmation panel must be independent. The fixed replacement baseline achieved the lowest observed average WER. Deployment requires measuring latency and testing blind resemblance.

## Optional four-GPU comparison

Use `bash retake.sh --stage-gpu` to stage Qwen, then `bash retake.sh --gpu` with four visible GPUs. Timing limits are managed by the operator. Stop any paid reservation when done.

- Four speakers, two starts and two actual alternate takes per speaker. The runner records acquisition and routing choices before rendering three locked scoring lines.
- Qwen receives up to eight requests per generation call, across one worker per GPU. Each worker loads one model, caches reference artifacts, and splits a batch on CUDA out-of-memory. CPU scoring overlaps with generation. The default uses greedy decoding so random draws do not depend on how jobs are grouped. Override the maximum batch size with `RETAKE_BATCH_SIZE` if needed.
- There are 272 renders total. The 240 ordinary cells support the complete conditioning comparison. The 32 additional cells use the same first take with high-frequency detail removed from one conditioning input at a time. This diagnostic preserves the transcript and duration. It tests which input reacts to the perturbation and whether that response helps choose what to record next.
- The report compares the fixed enrollment rules, the split-conditioning factorial, always collecting both diagnostic responses, and selective collection against random first probes. The random control integrates over uniformly allocating the same total number of second probes across all states. It has no access to individual selective stopping choices. Diagnostic counts are simulated from the full matrix. Actual run time is logged per generation batch.
- Main outputs are `paper-results.md`, `paper-results.json`, `paired-states.csv`, and per-speaker reports. Four speakers support a fixed-panel mechanistic comparison. Population benefit and compatibility with other renderers require separate evidence.

The included [CPU results](evidence/moss/paper-results.md) cover the earlier single-reference MOSS experiment. The GPU runner uses Qwen3-TTS Base 1.7B. Batched CUDA performance and the intervention results have yet to be measured.

## Data attribution

The 20 reference WAVs in `bank/` are excerpts from LibriSpeech test-clean by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, based on LibriVox readings. They were converted to mono 16 kHz PCM. Source utterance IDs and checksums are in `bank/bank.json`. [LibriSpeech release](https://www.openslr.org/12) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
