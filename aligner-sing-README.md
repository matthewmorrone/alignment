---
license: apache-2.0
language: ja
tags:
- coreml
- phoneme-recognition
- hubert
base_model: prj-beatrice/japanese-hubert-base-phoneme-ctc-v4
---

# Japanese HuBERT Phoneme Model, 4 s window — CoreML

[prj-beatrice/japanese-hubert-base-phoneme-ctc-v4](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v4)
@ f5fe070 (HuBERT base + CTC over OpenJTalk phonemes; fine-tuned from
[rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base) on ReazonSpeech), converted to a CoreML
mlprogram with coremltools 9.0 (torch 2.14.1) for the Kioku iOS app's Sing mode, which grades the
user's singing against the lyrics live, a few seconds of microphone audio at a time.

The same model, label set, precision and output as `aligner-hubert-v1`; only the input window differs.

`HubertPhonemeSing.mlmodelc.zip` is the compiled `HubertPhonemeSing.mlmodelc` directory.

- Input `audio`: `[1, 64000]` float32 — 4 s of 16 kHz mono, raw waveform (no normalisation).
- Output `logprobs`: `[1, 199, 42]` log-probabilities over
  `-aiueoNQkgsztdnhbpmyrwfjvSCTKGYHBPMRDUFWX*` — CTC blank; vowels (devoiced I/U merged into i/u);
  N = ん; Q = っ (cl); consonants; S sh, C ch, T ts, K ky, G gy, Y ny, H hy, B by, P py, M my, R ry, D dy,
  U ty, F fy, W kw, X gw; `*` = pause + silence. Clamped at −1e4.
- fp16 weights and compute, except normalisation / reduction / softmax ops kept in fp32.
  `export_sing_coreml.py` is the conversion script.

## License

Apache-2.0, as the upstream model. Upstream: prj-beatrice (fine-tune), rinna Co., Ltd. (base model,
Apache-2.0), trained on the ReazonSpeech corpus (Reazon Holdings).
