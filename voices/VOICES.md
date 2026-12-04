# Voice attribution

New consented library voices go in the table below (source, license, attribution, consent tier). Existing presets are listed in the README voices table and in `used_speakers.json`.

This file is updated by `scripts/add_voices.py` when run with `--apply`.

| Library name | Source | Speaker id | License | Consent tier | Attribution |
| --- | --- | --- | --- | --- | --- |
| Harbor | unmute-donations | `unmute:01c090f06631` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Yukon | unmute-donations | `unmute:4a53a73289af` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Piedmont | unmute-donations | `unmute:44ca3f35cc56` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Fen | unmute-donations | `unmute:d05069fe3b00` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Prairie | unmute-donations | `unmute:e553fa83a6fb` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Linden | unmute-donations | `unmute:3625f463173a` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Cedar | unmute-donations | `unmute:9a66` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |
| Quill | unmute-donations | `unmute:6484be7e9e32` | CC0 1.0 | a | Unmute Voice Donation Project (https://unmute.sh/voice-donation) |

## License links

- Unmute Voice Donation / CC0: https://unmute.sh/voice-donation and https://creativecommons.org/publicdomain/zero/1.0/
- Terms donors agreed to: https://kyutai.org/legal/Terms%20of%20Use%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf

If a donor withdraws consent, add their speaker id to `voices/denylist.json` (and the Voice Library Aggregator's denylist) and remove the files in a follow-up change. Email for Unmute withdrawals is unmute@kyutai.org. CC0 cannot retract third-party copies, but this repo should still honor a withdrawal.
