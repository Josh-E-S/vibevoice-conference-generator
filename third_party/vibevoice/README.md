# Vendored VibeVoice model code

This directory is a **verbatim snapshot** of the VibeVoice multi-speaker TTS model code (the `vibevoice` Python package: `modular/`, `processor/`, `schedule/`). The Modal backend (`backend_modal/modal_runner.py`) ships it into the GPU image. It is vendored because Microsoft removed the TTS code from `microsoft/VibeVoice` shortly after release, so it can no longer be fetched from the official repository's current history.

| | |
|---|---|
| Source | https://github.com/vibevoice-community/VibeVoice (community mirror that retains Microsoft's original commit history; first commit by Microsoft's VibeVoice authors, 2025-08-25) |
| Commit | `21c35b47011738375d7818ce623b808dd587084a` (2025-09-01, "fix bug: from_pretrained of VibeVoiceProcessor") |
| License | MIT, `Copyright (c) 2025 Microsoft` — see [`LICENSE`](LICENSE) (byte-identical to the upstream `LICENSE`) |
| Why this commit | Inference-only code (no LoRA/finetuning/streaming/ASR additions), contains the `VibeVoiceProcessor.from_pretrained` fix, and matches the `transformers==4.51.3` / `accelerate==1.6.0` pins in `modal_runner.py` (upstream: "we develop this project on transformers==4.51.3, later version may not be compatible"). |

## What is included

`vibevoice/__init__.py`, `vibevoice/modular/*.py`, `vibevoice/processor/*.py`, `vibevoice/schedule/*.py` — copied unmodified. Not included: `vibevoice/scripts/` (nnscaler checkpoint converter), `vibevoice/configs/`, demos, docs, finetuning code, and the upstream demo voice WAVs.

## Do not edit in place

Keep this directory identical to the upstream commit so provenance stays checkable. `SHA256SUMS` lists the hash of every vendored file; verify with:

```
cd third_party/vibevoice && sha256sum -c SHA256SUMS
```

To change behavior, patch in `backend_modal/modal_runner.py` (or record a deliberate local patch here and in `NOTICE`). To update the snapshot, re-copy from a new upstream commit, update this file and `SHA256SUMS`, and do a test render before promoting.

## Model weights

The weights are not vendored; they are downloaded at image build time and pinned by Hugging Face revision in `backend_modal/modal_runner.py` (`MODEL_REPOS`, `TOKENIZER_REPOS`). Both checkpoints are tagged MIT on the Hub; the tokenizer repos are Apache-2.0. See the root `NOTICE`.
