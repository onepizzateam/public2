# Retake voice enrollment experiment

## Can the first recording tell us which line a person should read?

**Current verdict.** No demonstrated benefit from matching scripts to individuals. The better of two candidate recordings was consistent for 10 of 18 speakers across two target and anchor combinations. The contrast correlation was 0.370 (one-sided permutation p = 0.06536, speaker bootstrap interval −0.102 to 0.739). The locked kernel and its training-mean control both chose a0020 every time. The frozen text ranker chose a0019 every time, tying that fixed baseline. In a post hoc check, removing the population average changed requests but improved similarity by just 0.00057 over the same mix assigned randomly. Word error increased from 10.19% to 12.04%.

The [locked comparison](evidence/crossed/lock.json) uses a fully crossed panel from the [CMU Arctic mirror](https://huggingface.co/datasets/MikhailT/cmu-arctic). All 18 speakers read the same starter (a0003), candidates (a0019, a0020) and evaluation anchors (a0010, a0012). Two new target sentences per candidate yield 72 CPU syntheses. The original ranker chose a0019 for all 18 speakers. That is a fixed script baseline on this panel.

Run on Linux with the CPU prerequisites below. Audio and embeddings stay in the run directory or process memory. The cached-assets API must serve the pinned dataset revision.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && bash retake.sh --crossed
```

Read the [speaker contrast results](evidence/crossed/scores.md) and [sensitivity checks](evidence/crossed/robustness.md). The protocol was written locally before synthesis and published during execution. The secondary model uses other speakers' synthesis outcomes to learn which of two shared scripts to request from a starter embedding. This is a different prediction problem from [ranking existing recordings](https://arxiv.org/abs/2610.40372). The kernel estimator itself is standard. The test addresses one specific two-line menu and cannot establish generalization to arbitrary new scripts.

### What the earlier comparison could measure

The [prior-panel controls](evidence/crossed/controls.json) refit the pairwise predictor with candidate composition and length only. Under the same panel splits that model scored 0.3984 mean cosine. Averaging over every other speaker's starter in the same panel gave 0.4015. The original starter gave 0.4080. Swaps changed 22.6% of decisions on average across speakers. The swapped starter also changes transcript and duration, so the difference cannot be assigned to speaker identity. Run `python scripts/arctic_controls.py DATA` using the previous panel layout and signals below, with the crossed run under `DATA/arctic-v1`.

### Separating script preference from take quality

Let D(i,r,t) be the difference in synthesis similarity between lines C and D for speaker i, recording session r and target t. A simple variance model is

```text
D(i,r,t) = target mean(t) + persistent preference(i) + take effect(i,r) + noise(i,r,t)
```

With independent zero-mean components, covariance across two targets from the same session includes both preference variance and take variance. A second anchor changes the measurement but leaves the take unchanged. Across independent sessions and targets the shared component is persistent preference under these assumptions. Shared channel and environment effects would violate independence.

A stronger test needs two independent reads per speaker and script, counterbalanced order, splitting by speaker and script pair, and a second synthesizer. Train on the first session of training speakers. Evaluate unseen speakers on independently recorded reads and held-out targets. Include the starter as a no-cost option, a globally learned script, duration-only and equal-cost random policies. Keep intelligibility, similarity, user recording time and inference latency separate. The two-target diagnostic oracle spends both recordings and cannot serve as the product policy.

## Guided sentence acquisition on CPU

**Decision.** Keep the first recording by default. If another read is already wanted, the paired model is a promising inexpensive way to choose the next line. No evidence supports replacing the starter automatically.

On [eight new voices](evidence/acquisition/request-results.md), the learned request reached 0.3861 mean similarity versus 0.3750 for uniform, 0.3800 for coverage and 0.3633 for fixed replacement. It won against uniform for five of eight speakers. The primary criterion failed (two-sided p = 0.4531). Keeping the starter scored 0.4137 with 2.50% Whisper WER, compared with 10.00% for paired. Even the [best possible forced choices](evidence/acquisition/hindsight.md) in this small pool fell short of keeping the starter on mean similarity.

The [three-panel exploratory analysis](evidence/acquisition/value.md) refits the ranker on two panels and evaluates the third. Paired beat uniform on mean similarity in each fold. The learned stopping policies performed poorly. Dropping the diagnostic error feature changed zero of 24 starter decisions. This permits skipping a median 22.21 seconds of probe synthesis on the eight-speaker machine run. It also weakens the case for the current feedback mechanism. A separate [backup replay](evidence/acquisition/backup.md) found a fixed alternate slightly better than paired on independent transcription error. These follow-up analyses reuse panels already seen during design.

### Fast sentence selection

Use the CPU Python environment with `cmudict==1.1.3` installed. The following entirely local example takes a starter transcript, its duration in seconds and two proposed lines. It returns the recommended text, zero-based index and an uncalibrated score gap. It does not decide whether another recording is needed. Use comparable English lines in the 4–6 second range.

```bash
python scripts/suggest_request.py evidence/acquisition/model.json "We took the last train home after dinner." 4.8 "The morning rain left silver drops along the railing." "They packed six blue jackets before the bus arrived."
```

### Reproduce the experiment

This experiment asks which sentence to request **before hearing either candidate recording**. Run the locked eight-speaker comparison on Linux with one command.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && bash retake.sh --acquire
```

The runner caches the original [LibriSpeech test-clean archive](https://www.openslr.org/12) by Panayotov et al. and verifies the input checksum. The experiment uses the English [CMU pronunciation dictionary](https://github.com/cmusphinx/cmudict), a frozen Rust MOSS-TTS-Nano CPU worker and 64 renders in four batches of 16. It requires no manual ratings. Generated audio stays in the local run directory.

### Hypothesis and prior work

The question is whether an unread line's expected benefit for a particular speaker can be predicted from that person's first recording and diagnostic failures. [Turetzky and Adi](https://arxiv.org/abs/2610.40372) learn from synthesis outcomes to rank already recorded prompts. [Error-driven ASR personalization](https://arxiv.org/abs/2103.03142) uses phonetic errors to select what to record for recognition training. Retake tests their intersection in frozen-model cloning. Reusing ridge regression, phone alignment or error-directed selection alone carries no priority claim.

### Methods

- **Repair** aligns expected and recognized phone sequences. Each substitution or deletion adds a vote to the missing sound. A candidate can cover each sound twice, with lower weight for sounds already present in the starter. The score divides by estimated speaking time with a four-second floor. The first CMU pronunciation is used. Unknown words contribute no repair votes.
- **Voiced gain** values a diminishing increase in phone counts, doubling the value of vowels and sonorants. This tests whether voice-bearing sounds carry more information than character coverage.
- **Paired predictor** fits 17 coefficients from differences between candidate transcripts for the same speaker and starter. The training response is the difference in mean anchor similarity over three speaker encoders and three scoring lines. Each training speaker contributes equal total weight. The prior two panels supply eight training speakers with two starters each. Each starter has three other references for pairwise training. Repeated comparisons do not add independent speakers. The model fixes ridge strength at 16. Earlier data serve as development data only.
- **Controls** include keeping the starter, always requesting the first alternate C, the exact expectation over both alternatives, new character or phone coverage, and the old character-based probe policy. A swapped starter tests speaker dependence. A perfect probe transcript removes the repair signal. Swapping the starter also changes its transcript.
- **Exploratory extensions** use either the starter's spectral energy distribution, relative dynamics and speech rate to weight local predictors, or a stop action when there are no substituted or missing phones. Compare acoustic weighting with pooled weights. Compare the stop policy both with requesting from the same users and with the same expected number of randomly assigned requests. The latter averages the marginal outcomes for a uniform subset of the specified size.

### Evaluation boundary

The bank selects candidate pairs within 350 ms and two words of one another using corpus metadata before policy execution. The policy receives text, starter information and probe transcripts. Only scoring uses candidate audio and an independent reference. The simulator replays actual readings. It does not observe behavior in response to newly written scripts. A reserved fifth clip is unused in this version. Two scoring lines per speaker limit generalization.

The primary result is paired minus uniform mean cosine across ERes2Net, CAM++ and WeSpeaker ResNet34-LM. Success requires positive difference, a two-sided exact speaker sign-flip p below .05 and no increase in Whisper WER. This screen does not establish statistical noninferiority for WER. The same three encoder families define training and evaluation. They may share data and [miss rhythmic aspects of identity](https://arxiv.org/abs/2507.02176). Zipformer provides a second transcription. Secondary comparisons are descriptive.

The [frozen decisions](evidence/acquisition/frozen.json) and [secondary choices](evidence/acquisition/secondary.json) record the original Windows CPU run. Absolute timings and numerical values can vary by platform. The latter choices were saved during rendering, before scoring. Reproduction uses the frozen training parameters and recomputes the requests.

To refit from earlier local runs, place the development bank under `DATA/paper-bank-final`, its scored run under `DATA/paper-moss-scored`, and the previous holdout run under `DATA/replacement-v1`. Both runs need the automatic voice benchmarks below. Use the CPU Python environment with `cmudict==1.1.3`. For a new run directory containing only the bank and starter probes, run the following before scoring.

```bash
python scripts/request_fit.py train DATA model.json
python scripts/request_fit.py freeze RUN model.json
python scripts/request_active.py RUN contexts.json --train-from DATA
```

For the exploratory analyses, place the completed acquisition run under `DATA/request-v2` with the earlier runs in the layout above. Cache `eres2net.onnx` and `zipformer-small.tar.bz2` in `DATA` or allow the scripts to download them. The earlier runs need the completion benchmark transcript caches. Run the following from the repository root.

```bash
python scripts/request_signal.py DATA
python scripts/request_value.py DATA
python scripts/request_backup.py DATA
```

The default Linux command builds the Rust MOSS-TTS-Nano worker and runs the CPU experiment. It uses ONNX Runtime, CPU int8 Whisper and ERes2Net. Use a CPU machine with Git, curl, writable storage, a C/C++ toolchain, pkg-config and OpenSSL development headers. On Debian or Ubuntu, the script can install missing build prerequisites when run as root.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && bash retake.sh
```

The script pulls this repository into `.retake-remote/source`, sets up a Python 3.12 environment, caches the pinned models, and writes results under `.retake-remote/results/`. Set `RETAKE_ROOT` to use another persistent path. Use `bash retake.sh --stage-only` to cache CPU assets. Set `RETAKE_WORKER` to reuse an existing compatible worker binary. A previously downloaded GPU-only bootstrap must be downloaded again.

## Independent CPU replacement experiment

**Outcome on the first held-out panel.** Guided replacement and keeping the initial clip tied at 5.00% Whisper WER and 6.25% Zipformer WER. Both alternates received the same Whisper WER for every speaker, and one scoring sentence accounted for all 16 word errors. Whisper could not distinguish any forced-replacement strategy here. Zipformer favored plain text coverage descriptively. The guided arm had higher anchor cosine than keeping the starter, but a fixed alternate scored slightly higher still. Two probes cost a median 20.86 seconds of CPU worker time on the test machine under concurrent load. There is no demonstrated reason to impose that wait on every user.

Run the held-out panel with a second recognizer on Linux. This command downloads the [LibriSpeech test-clean archive](https://www.openslr.org/12) and verifies its SHA-256. Omit `RETAKE_CHECK_ASR=1` to skip the additional 112 MB model.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && RETAKE_CHECK_ASR=1 bash retake.sh --holdout
```

The runner creates a separate bank of four speakers with new probe and scoring texts. It chooses two starting clips and two alternate clips per speaker. The alternates match each other within 350 ms and two words. A fifth recording is reserved for judging speaker similarity. Each starter gets two diagnostic renders. Before scoring, the policy chooses between the two **transcripts** using within-word character trigrams and probe error rates. Then the worker renders three target lines for each of the four possible references once. This yields 16 probes and 48 scoring files. Policies share those files, and the two starts share the same alternatives. There are four independent speakers.

Read the [paired results](evidence/holdout/holdout.md) and the [post hoc ASR check](evidence/holdout/asr-check.md). The primary question is whether always replacing the starter with the requested read improves WER. The uniform and coverage controls isolate how much the choice adds. This experiment uses existing readings. It cannot predict whether a person will read a newly written line as intended. It evaluates a frozen synthesizer and a deterministic request rule. The learned selector below is a separate development experiment.

## Automatic voice benchmarks

Run the CPU audit without any listening task. Omit `--holdout` to score the development panel instead.

```bash
curl -fsSLo retake.sh https://raw.githubusercontent.com/onepizzateam/public2/main/scripts/bootstrap_public_retake.sh && RETAKE_BENCHMARK=1 bash retake.sh --holdout
```

The extra evaluation downloads about 580 MB of checksummed weights. It runs locally with ONNX Runtime. Three speaker encoders compare each target with a separate real recording. [UTMOS22](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) predicts subjective quality. [DNSMOS P.835](https://arxiv.org/abs/2110.01763) provides an additional check for signal degradation. The retry simulation uses Whisper to flag incomplete endings and Zipformer to measure subsequent intelligibility. Model scores do not establish listener preference.

See the [held-out audit](evidence/holdout/voice-audit.md) and [development audit](evidence/development/voice-audit.md). Both use existing CPU renders. No benchmark scores were used to train the synthesizer.

## Optional listening study

Set `RETAKE_LISTEN=1` on the holdout command to create a local `listen.html`. The eight randomized pairs cover both starts for each speaker, rotating scoring sentences in a fixed order before shuffling. Keep `private-assignment.json` with the run. To tally the downloaded answers from the original launch directory, set `RUN` to the printed CPU results path and `ANSWERS` to the downloaded file.

```bash
root=${RETAKE_ROOT:-"$PWD/.retake-remote"}
"$root/cpu-env/bin/python" "$root/source/scripts/listen_replacement.py" "$RUN" --answers "$ANSWERS"
```

## CPU training experiment

The Rust worker batches eight probes and twelve scoring renders per speaker in separate phases, sharing one model load per batch. Each phase groups jobs by reference. Across four speakers this costs 80 renders. The postprocessor reads only the probe WAVs and frozen decisions to train a four-coefficient ridge selector. It compares the generated voice against both available takes, with the independent scoring anchor excluded. Features are paired differences in word error rate, deletion rate, mean resemblance and disagreement between the two resemblance scores. The training target is the change in error rate on a different probe line. Each fold trains on three speakers, then selects for the fourth. The TTS model stays frozen.

Find coefficients and choices in `cpu-folds.json` and the comparison in `cpu-comparison/paper-results.md`. The acquisition rule is shared across replacement arms. Comparing forced replacement, the original gate, the symmetric gate, and the learned selector with and without the gate isolates post-capture selection. It does not establish a gain from generating a new sentence. The single-reference CPU engine uses real alternate recordings. The split-input perturbation is specific to Qwen.

### What motivated the design

[Pocket TTS](https://kyutai.org/pocket-tts/) and [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) demonstrate CPU-scale cloning. [ONNX Runtime threading guidance](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) motivates measuring contention before spawning additional renderer processes. The current CPU batch is sequential with model reuse. [Turetzky and Adi](https://arxiv.org/abs/2610.40372) already train reference rankers on synthesis outcomes. The candidate contribution here is predicting paired improvement across probes while controlling first-take bias at fixed recording cost. [CuteTTS](https://arxiv.org/abs/2608.08638) studies decoder distillation, a separate speed comparison that would require its own trained decoder.

The [CPU comparison](evidence/cpu-comparison/paper-results.md) reuses 80 MOSS outputs from the same four-speaker panel that motivated the change. This is exploratory, even with speaker-held-out training. Forced replacement achieved the lowest observed average WER there. Compare policies within each panel because the new scoring sentences differ in difficulty and length.

[Error-driven ASR personalization](https://arxiv.org/abs/2103.03142) already uses speaker-specific phoneme errors to request sentences under a recording budget. The open question for Retake is whether a cheap pre-recording predictor can estimate **the benefit of asking this speaker for this line over keeping their current voice**. A useful test must include stopping, equal-duration random requests, an audio-only ranker after recording, and a held-out assessment of likeness. Character overlap is a baseline for this question.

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
