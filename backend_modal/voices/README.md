# Reference voices (private, not in git)

The Modal backend conditions each speaker on a short reference recording.
These recordings are private assets kept out of git (audio files in this
directory are gitignored), so they must be placed here **before**
`modal deploy backend_modal/modal_runner.py`. The deploy aborts with an error
if the directory has no audio files.

- One file per preset, ~60 s each (longer clips are trimmed to 60 s).
- Formats: `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`.
- The **file stem is the preset name** (`Josh.wav` -> preset `Josh`).
- Most presets are LibriVox recordings (see the voice table in the top-level README).

Presets the app expects (`VOICE_INFO` in `app.py`):

Josh, Cylinder, Statesman, Novella, Eyre, Ishmael, Traveller, Dublin, Badger,
Meadow, Abbey, Avonlea, Sunshine, Cherry, Chicago, Janus, Starchild
