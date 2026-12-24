# Post hoc recognizer check

[Zipformer small](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-small-en-2023-06-26.tar.bz2) disagreed with Whisper tiny.en on 16/48 normalized transcripts. Both recognizers scored identical files with unchanged decisions. Shared mistakes are possible. Neither recognizer measures voice likeness.

| Policy | Whisper WER | Zipformer WER |
|---|---:|---:|
| keep | 5.00% | 6.25% |
| fixed | 5.00% | 5.00% |
| coverage | 5.00% | 2.50% |
| uniform | 5.00% | 3.75% |
| guided | 5.00% | 6.25% |

Separately, substituting Zipformer for Whisper on just the diagnostic probes would change 1/8 requests. Giving Whisper credit when the only difference on the first probe is fairy versus ferry would change 3/8 requests. This single-word check was chosen after inspecting the transcripts. The table retains all original requests.
