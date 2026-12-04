# Voice library sources and the add-voices process

This repo's voice library is a **one-to-one prompt catalog**: each preset
is a named speaker the product will clone. A copyright license that allows
commercial *training or redistribution of audio* is not the same thing as
a speaker agreeing to be cloned as a product voice. The add-voices script
defaults to sources in tier A only.

## How the library works today

| Piece | Location | Format |
| --- | --- | --- |
| Catalog (name, gender, tags, color, list order) | `VOICE_INFO` in `app.py` | Python dict; drives `/api/voices` and the UI |
| Preview clips | `public/voices/{Name}.m4a` or `.mp3` (Git LFS) | LibriVox-era previews: 60 s, AAC-LC, 24 kHz, mono, 32 kbps. Older "original" presets are ~30 s MP3 at 44.1 kHz. Josh's own preview is ~29 s AAC at 24 kHz. |
| Conditioning references | `backend_modal/voices/` (gitignored; shipped to Modal) | Documented as 60 s, 24 kHz, mono WAV. VibeVoice itself is documented as 3–10 s, 24 kHz, mono. |
| Custom clones | Browser IndexedDB only | First 30 s of an in-app recording or upload, after the consent checkbox |

There is no separate metadata file in the tree today. Adding a preset means:
a catalog entry, a preview in `public/voices/`, and a reference WAV that
must reach the Modal image (`backend_modal/voices/`, or a future tracked
`voices/references/` directory merged at deploy time). Audio is already on
Git LFS. A 10 s 24 kHz mono 16-bit WAV is ~480 KB; keep references short.

Current presets (25): Josh (author's own voice — tier A); Cylinder and
Statesman (pre-1923 historical recordings — do not add more public-figure
orators); ten LibriVox readers (tier B, already shipped); Cherry, Chicago,
Janus, Starchild (labeled "Original preset" — provenance not documented in
the repo, review before treating them as consented).

## Consent tiers

### A — Explicitly consented for voice cloning / TTS voice prompts

Use these as named library voices (fictional display names except where a
license requires a specific name).

| Source | License | Why it qualifies | Notes |
| --- | --- | --- | --- |
| [Kyutai Unmute Voice Donation Project](https://unmute.sh/voice-donation) (228 verified voices, Jun 2025–Feb 2026), `voice-donations/` in [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | Donors checked terms that the clip would be published openly for TTS, and were warned their voice may be replicated to say things they never said. Terms: [PDF](https://kyutai.org/legal/Terms%20of%20Use%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf). Privacy policy repeats the replication warning. Contributors are 18+. | **Primary batch source until `/workspace/voice-library/catalog.json` exists.** Clips are typically 10.00 s, 16-bit mono WAV (often 24 kHz; some are 32 kHz and get resampled). Official filenames are either a short hex id or a donor-chosen name; **never commit or publish donor-chosen filenames**. The adder stores official hex ids as `unmute:<hex>`, and otherwise `unmute:` plus `sha256("unmute-stem:" + official_stem)[:12]`, plus a `content_sha256` and URL fingerprints so a later voice-library import of the same clip is skipped. Prefer `*_enhanced.wav` when present unless it is clearly worse. Honor takedowns in `denylist.json` and in the aggregator's denylist (donors can email unmute@kyutai.org; CC0 means Kyutai cannot retract third-party copies, but we should drop a voice if asked). Carry catalog attribution text verbatim (required for Jenny and Alba MacKenna). |
| Author / in-app clones with the product consent gate | n/a | The speaker is Josh, or a visitor who accepted the responsible-use terms and has rights to the uploaded clip. | Josh is already the default Speaker 1. Visitor clones stay in the browser and are not added to the shared library. |
| [Jenny TTS dataset](https://github.com/dioco-group/jenny-tts-dataset) (Irish English, ~30 h, 48 kHz) | Custom: commercial use allowed; UI must call the voice **"Jenny"** and, where practical, **"Jenny (Dioco)"** | Jenny recorded the corpus for TTS and permits commercial use under that naming rule. | One speaker only. Do not relabel her as a fictional library name. |
| [Thorsten-Voice](https://www.thorsten-voice.de/en/about/) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | Thorsten Müller donated his voice in 2019 specifically "so that it could become a foundation for free artificial voices," including commercial use. | German, one speaker. Useful if the product adds German; not an English diversity source. |
| Alba MacKenna character set in [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) `alba-mackenna/` (Casual, Merchant, Announcer, …) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Released by the voice actor in a TTS voice-prompt pack. Attribution required. | A few acted styles, not a large diverse pool. |
| Commissioned / contracted talent (e.g. SpeechData.ai, Voices.com, VoicesBazaar) when the contract names commercial TTS and voice cloning and allows redistribution | Per contract | Purpose-specific, written consent. | Do not commit audio to this repo unless the contract allows public redistribution. |

Kyutai's `unmute-prod-website/` folder also contains some **Kyutai-owned CC0** recordings, which can be treated as tier A after excluding the files they themselves flag as Expresso (NC), VCTK, or the 1940 de Gaulle appeal (public figure — out of scope).

Official VibeVoice demo prompts (Alice, Carter, Maya, …) are MIT-licensed as model voice prompts, but the **human or synthetic provenance of those recordings is not documented** on the source pages. Do not treat them as tier A until provenance is confirmed. They are also the "generic VibeVoice" set this work is meant to expand past.

Purely synthetic / designed voices can be tier A only when the pack itself is permissively licensed **and** is not a thin wrap of an unconsented real speaker. Bark, Chatterbox, CosyVoice, or Piper *outputs* are not automatically tier A.

### B — Commercial-data-OK, but no informed cloning consent

Fine for **blended model training** (no single-speaker product identity) when the license and any extra host terms are followed. **Not** for one-to-one library voices.

| Source | License (verified) | Why it is only tier B |
| --- | --- | --- |
| [LibriVox](https://librivox.org/pages/public-domain/) recordings (and packs such as Voice-Zero that curate them) | Public domain in the US (volunteer donation of the *recording*) | PD is a copyright waiver, not consent to clone a person's voice. LibriVox's [AI wiki](https://wiki.librivox.org/index.php?title=LibriVox_and_Artificial_Intelligence_%28AI%29) says trainers may legally use the files without permission; [forum discussion](https://forum.librivox.org/viewtopic.php?t=110318) (2024–2026) distinguishes moral / personality rights and records readers asking for opt-in. Many current library presets already come from here — treat them as legacy, do not add more this way. |
| [LibriTTS-R](https://www.openslr.org/141/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Restored LibriVox/LibriSpeech speech. Commercial training with attribution; speakers were not asked about product voice cloning. |
| [CSTR VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([license_text.txt](https://datashare.ed.ac.uk/bitstream/handle/10283/3443/license_text.txt)) | Recorded for a research "Voice Cloning Toolkit" (speaker-adaptive TTS). That is research consent for a corpus, not an agreement that each speaker becomes a shipped product persona. |
| [Hi-Fi TTS](https://openslr.org/109/) (NVIDIA) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Built from LibriVox + Gutenberg; same consent gap as LibriTTS. Only 10 speakers. |
| [CML-TTS](https://openslr.org/146/) (used in kyutai/tts-voices `cml-tts/`) | CC BY 4.0 | Derived from Multilingual LibriSpeech / LibriVox-style audiobook data. |

### C — Excluded from this library (and usually from training too)

| Source | Reason |
| --- | --- |
| [EARS](https://github.com/facebookresearch/ears_dataset) | Official license [CC BY-NC 4.0](https://github.com/facebookresearch/ears_dataset/blob/main/LICENSE). Non-commercial only. |
| [Expresso](https://speechbot.github.io/expresso/) (Meta) | CC BY-NC 4.0. Non-commercial only. |
| Emilia (main Amphion set) | CC BY-NC 4.0. (Emilia-YODAS is separately CC BY 4.0 but is in-the-wild / gated — still no per-speaker cloning consent; do not use for library voices.) |
| [Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets) and [GLOBE](https://arxiv.org/html/2406.14875) (CV-derived) | Audio is CC0, but speakers consented to an **ASR** dataset, not voice cloning. Mozilla Data Collective download terms ask you not to re-host the dataset and not to identify speakers. GLOBE publishes speaker metadata on top of CV audio. Unsuitable for a public named-voice library. |
| L2-ARCTIC; Speech Accent Archive | Non-commercial and/or share-alike with no cloning consent. |
| VoxCeleb and any celebrity / real public-figure audio (including historical political speeches such as Nation's Forum addresses) | Product policy: no public-figure cloning. |
| RyanSpeech and other CC BY-NC-SA TTS corpora | Non-commercial (and often share-alike). |
| Any pack with unclear consent, scraped "in the wild" speech, or "community voice" files without a license and a speaker agreement | Out. |

## Repeatable process (5–10 voices per run)

```bash
# Dry run (default source: voice-library if /workspace/voice-library/catalog.json
# exists, otherwise unmute-donations)
python3 scripts/add_voices.py --count 8

# Unmute snapshot (used until the aggregator library is ready)
python3 scripts/add_voices.py --count 8 --source unmute-donations \
  --cache-dir /path/to/kyutai-tts-voices/voice-donations

# After review, write previews + reference WAVs + VOICE_INFO, still no git push
python3 scripts/add_voices.py --count 8 --apply
```

The script:

1. Loads `voices/used_speakers.json` and `voices/denylist.json`. When the source is `voice-library`, it also reads that library's `catalog.json`, `voices/<id>/meta.json`, `voices/<id>/reference.wav`, and `denylist.json` every run.
2. Defaults to `voice-library` once that catalog exists; otherwise Kyutai Unmute donations. Only `status=cleared` and `usage=one_to_one` rows are imported from the library.
3. Skips used and denylisted identities (speaker id, upstream id, source URL, URL fingerprints, and `content_sha256`); refuses tier B/C sources unless `--allow-tier-b` is passed (that flag is for research experiments, not library PRs).
4. For Unmute donations, runs an English-only filter (faster-whisper, plus a transcript fallback when language-id is low-confidence) and DSP quality/trait estimates (gender presentation from F0, age band, pace, timbre, energy). Results are cached in `voices/analysis_cache.json` (no transcripts or donor filenames). Diversity covers gender, accent when known, age, timbre, and pace.
5. Confirms each clip (ffmpeg): mono, 24 kHz, at least `MIN_SECONDS` of speech (default 8). Does **not** pad short donations to 60 s — 10 s matches VibeVoice's own prompt guidance. Trailing-silence trim uses `stop_periods=-1` so a mid-clip pause is not treated as the end of the file.
6. Writes `voices/references/{Name}.wav`, `public/voices/{Name}.m4a` (AAC 24 kHz mono 32 kbps), stages a copy into gitignored `backend_modal/voices/`, updates `used_speakers.json` and `voices/VOICES.md`, and upserts `VOICE_INFO` in `app.py` with gender and tags. Library attribution text is copied verbatim.
7. Display names are fictional (Abbey-style) and must not be donor or celebrity names. Jenny is the license-required exception.

Git LFS already tracks `*.wav` and `*.m4a`. `backend_modal/` is gitignored for the Hugging Face Space, so reference WAVs should live in tracked `voices/references/` and be copied or merged into the Modal mount at deploy time (`backend_modal/voices/` remains the local override for voices that were never committed, including the existing 60 s set).

## Loudness and quality gates

New consented voices are normalized and checked before they are added:

| Check | Tool | Threshold |
| --- | --- | --- |
| Integrated loudness | ffmpeg `loudnorm` two-pass + `ebur128` | **-20 LUFS** (validator tolerance ±1 LU; same target as the Voice Library Aggregator) |
| True peak | ffmpeg `ebur128=peak=true` | **≤ −1.5 dBTP**. Processing targets −2.0 dBTP so AAC previews keep headroom. |
| Noise-floor pumping | required gain to −20 LUFS | Reject if boost > 15 dB, or > 12 dB when DNSMOS BAK < 3.2 / SNR is weak. Do not over-amplify a quiet noisy clip. |
| Speech quality | Microsoft **DNSMOS P.835** (`speechmos`, SIG / BAK / OVRL, 1–5) | SIG ≥ 3.0, BAK ≥ 3.0, OVRL ≥ 3.0 |
| Effective bandwidth | 200 Hz-band spectrum vs 1–4 kHz peak (45 dB) | Reject if the high-frequency edge is **< 7 kHz** (narrowband / heavily low-passed) |
| Clipping | sample ratio at full scale | Reject if clip fraction > 0.01 |
| SNR | energy-split, only when a pause floor exists (`silence_frac` ≥ 0.08) | Reject if SNR < 8 dB |
| Reverb / C50 | — | Not wired; no lightweight established C50 estimator is in the pipeline yet |

`scripts/check_voice_levels.py` measures every file in `public/voices/` and `voices/references/` against the loudness/peak spec. **Legacy presets** (the original 17) are warnings only and are not rewritten. **New** voices fail the check if they are out of spec. Daily audits run this during the repo-audit conformance phase when voice assets are present.

## Hooking this into the daily audit routine

The audit orchestrator should **not** harvest LibriVox/VCTK/LibriTTS "to expand the library." After a human has accepted a dry-run list (and tagged gender), a routine can run the `--apply` command on a `repo-reviewer/voices-batch-N` branch, run `python -m pytest tests`, and open a PR. Never merge, never push `main`, never force-push or delete. Coordinate with the Voice Library Aggregator so both bots do not ship overlapping or conflicting consent rules. If a donor asks to be removed, add their id to `denylist.json` and drop the files in a follow-up PR.
