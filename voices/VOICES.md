# Voice attribution

New consented library voices go in the table below (source, license, attribution, consent tier). Existing presets are listed in the README voices table and in `used_speakers.json`.

This file is updated by `scripts/add_voices.py` when run with `--apply`.

| Library name | Source | Speaker id | Language | License | Consent tier | Attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Thorsten | voice-library | `voice-library:de-donor-0001` | German (`de`) | CC0-1.0 | a | Thorsten (Thorsten-Voice dataset, CC0 1.0) |
| Jenny (Dioco) | voice-library | `voice-library:dioco-irish-en-0001` | English (`en`) | LicenseRef-Jenny-Dioco-Attribution | a | Required: refer to the voice as "Jenny" and, where at all practical, "Jenny (Dioco)" in any software/website/voice interface that generates audio from this voice. Do not claim the dataset as your own. |
| Marlow | voice-library | `voice-library:kyutai-actor-announcer` | English (`en`) | CC-BY-4.0 | a | Voice by Alba MacKenna, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via kyutai/tts-voices (https://huggingface.co/kyutai/tts-voices). Modified: resampled to 24 kHz mono, trimmed, loudness-normalized. |
| Keel | voice-library | `voice-library:kyutai-actor-casual` | English (`en`) | CC-BY-4.0 | a | Voice by Alba MacKenna, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via kyutai/tts-voices (https://huggingface.co/kyutai/tts-voices). Modified: resampled to 24 kHz mono, trimmed, loudness-normalized. |
| Thistle | voice-library | `voice-library:kyutai-actor-merchant` | English (`en`) | CC-BY-4.0 | a | Voice by Alba MacKenna, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via kyutai/tts-voices (https://huggingface.co/kyutai/tts-voices). Modified: resampled to 24 kHz mono, trimmed, loudness-normalized. |
| Ember | voice-library | `voice-library:kyutai-donor-0003` | English (`en`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Sierra | voice-library | `voice-library:kyutai-donor-0004` | Spanish (`es`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Cove | voice-library | `voice-library:kyutai-donor-0006` | English (`en`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Wren | voice-library | `voice-library:kyutai-donor-0008` | French (`fr`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Flint | voice-library | `voice-library:kyutai-donor-0009` | English (`en`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Lotus | voice-library | `voice-library:kyutai-donor-0015` | English (`en`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Bramble | voice-library | `voice-library:kyutai-donor-0016` | English (`en`) | CC0-1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Harbor | unmute-donations | `unmute:01c090f06631` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Yukon | unmute-donations | `unmute:4a53a73289af` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Fen | unmute-donations | `unmute:d05069fe3b00` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Prairie | unmute-donations | `unmute:e553fa83a6fb` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Cedar | unmute-donations | `unmute:9a66` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Quill | unmute-donations | `unmute:6484be7e9e32` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Solstice | unmute-donations | `unmute:c2eb7783b731` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Beacon | unmute-donations | `unmute:84ceef5b0773` | English (`en`) | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |


## Languages

Batch 2 imported cleared `one_to_one` voices from the vetted voice library, including non-English voices that passed the audio quality gate. Non-English presets in this library:

- **Thorsten** — German (`de`), Thorsten-Voice dataset, CC0 1.0
- **Sierra** — Spanish (`es`), Kyutai Unmute Voice Donation, CC0 1.0
- **Wren** — French (`fr`), Kyutai Unmute Voice Donation, CC0 1.0

`kyutai-donor-0017` (Spanish) was not imported because it failed the quality gate (DNSMOS OVRL 2.913 < 3.0).

## Required attributions

- **Jenny (Dioco)** (`dioco-irish-en-0001`): refer to this voice as "Jenny" and, where practical, "Jenny (Dioco)". The preset display name is **Jenny (Dioco)**. Required attribution: refer to the voice as "Jenny" and, where at all practical, "Jenny (Dioco)" in any software/website/voice interface that generates audio from this voice. Do not claim the dataset as your own.
- **Marlow, Keel, Thistle** (`kyutai-actor-announcer`, `kyutai-actor-casual`, `kyutai-actor-merchant`): Voice by Alba MacKenna, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via kyutai/tts-voices (https://huggingface.co/kyutai/tts-voices). Modified: resampled to 24 kHz mono, trimmed, loudness-normalized.
- **Thorsten** (`de-donor-0001`): Thorsten, Thorsten-Voice dataset, CC0 1.0.
- Kyutai Unmute donors: CC0 1.0, Unmute Voice Donation Project. Donor identities are not published.

## License links

- Unmute Voice Donation / CC0: https://unmute.sh/voice-donation and https://creativecommons.org/publicdomain/zero/1.0/
- Terms donors agreed to: https://kyutai.org/legal/Terms%20of%20Use%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf

If a donor withdraws consent, add their speaker id to `voices/denylist.json` (and the Voice Library Aggregator's denylist) and remove the files in a follow-up change. Email for Unmute withdrawals is unmute@kyutai.org. CC0 cannot retract third-party copies, but this repo should still honor a withdrawal.
