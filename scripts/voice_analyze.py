#!/usr/bin/env python3
"""Language ID, quality checks, and trait estimates for reference clips.

Heavy models (faster-whisper, optional SpeechBrain) load only when needed.
Unit tests can inject stubs or use the DSP-only helpers.
"""
from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Callable

CACHE_VERSION = 2
LANG_MIN_CONF = 0.75
DEFAULT_WHISPER_MODEL = "base"

# Microsoft DNSMOS P.835 (SIG/BAK/OVRL) and bandwidth / pumping gates.
# MOS scale is 1-5; 3.0 is the conventional "fair or better" line.
DNSMOS_SIG_MIN = 3.0
DNSMOS_BAK_MIN = 3.0
DNSMOS_OVRL_MIN = 3.0
MIN_BANDWIDTH_HZ = 7000
CLIP_FRAC_MAX = 0.01
# BAK must be at least this high when a >12 dB boost would be required.
PUMP_BAK_MIN = 3.2

# CommonAccent-style labels we may emit; unknown stays "unspecified".
AGE_BANDS = ("youth", "adult", "older")


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {"version": CACHE_VERSION, "clips": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("clips", {})
    return data


def _sanitize_cache_payload(data: dict) -> dict:
    """Drop identifying or bulky fields before writing analysis_cache.json."""
    drop = ("transcript", "_origin_stem", "origin_stem", "origin_filename")
    out = dict(data)
    clips = out.get("clips")
    if isinstance(clips, dict):
        clean = {}
        for key, traits in clips.items():
            if not isinstance(traits, dict):
                clean[key] = traits
                continue
            clean[key] = {k: v for k, v in traits.items() if k not in drop}
        out["clips"] = clean
    return out


def save_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_cache_payload(data)
    payload["version"] = CACHE_VERSION
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_wav_mono_16(path: Path) -> tuple[int, list[int]]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"{path} is not 16-bit PCM")
    samples = list(struct.unpack("<" + "h" * (len(raw) // 2), raw))
    if ch == 2:
        samples = [(samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2)]
    elif ch != 1:
        raise ValueError(f"{path} has {ch} channels")
    return sr, samples


def _as_float_samples(samples: list[int] | "object") -> "object":
    import numpy as np
    return np.asarray(samples, dtype=np.float64)


def quality_metrics(samples: list[int], sr: int) -> dict:
    n = len(samples)
    if n == 0:
        return {"ok": False, "reason": "empty", "snr_db": 0.0, "clip_frac": 0.0, "silence_frac": 1.0, "rms": 0.0}
    import numpy as np
    s = _as_float_samples(samples)
    abs_s = np.abs(s)
    clip_frac = float(np.mean(abs_s >= 32700))
    # ~ -38 dBFS. Sample-level "silence" is a bad speech metric (crest factor
    # puts many samples below this even in active phrases). Use 20 ms frames
    # and only count pauses that last at least 80 ms.
    silence_thr = 400
    frame = max(1, int(sr * 0.02))
    n_frames = n // frame
    if n_frames == 0:
        silence_frac = 1.0
    else:
        frames = s[: n_frames * frame].reshape(n_frames, frame)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        low = frame_rms < silence_thr
        min_run = max(1, int(0.08 / 0.02))
        counted = np.zeros(n_frames, dtype=bool)
        i = 0
        while i < n_frames:
            if not low[i]:
                i += 1
                continue
            j = i
            while j < n_frames and low[j]:
                j += 1
            if j - i >= min_run:
                counted[i:j] = True
            i = j
        silence_frac = float(counted.mean())
    rms = float(np.sqrt(np.mean(s * s)))
    # Energy-split SNR still uses 20 ms frames (variable name reused below).
    # Energy-split SNR: bottom 20% vs top 50% of 20 ms frames
    frame = max(1, int(sr * 0.02))
    n_frames = (n - frame) // frame + 1 if n >= frame else 0
    if n_frames <= 0:
        energies = np.array([1.0])
    else:
        usable = s[: n_frames * frame].reshape(n_frames, frame)
        energies = np.mean(usable * usable, axis=1) + 1.0
        energies.sort()
    low = float(energies[: max(1, len(energies) // 5)].mean())
    high = float(energies[len(energies) // 2 :].mean())
    snr_db = 10.0 * math.log10(high / low) if low > 0 else 0.0
    reasons = []
    if clip_frac > 0.02:
        reasons.append("clipping")
    if silence_frac > 0.45:
        reasons.append("too_much_silence")
    # Energy-split SNR is only meaningful when a silence/noise floor exists.
    # Continuous speech or test tones have similar frame energy and a low
    # split-SNR even when the clip is clean.
    if silence_frac >= 0.08 and snr_db < 8.0:
        reasons.append("low_snr")
    if rms < 200:
        reasons.append("too_quiet")
    if n / sr < 8.0:
        reasons.append("too_short")
    return {
        "ok": not reasons,
        "reason": ",".join(reasons) if reasons else "",
        "snr_db": round(snr_db, 2),
        "clip_frac": round(clip_frac, 4),
        "silence_frac": round(silence_frac, 4),
        "rms": round(rms, 1),
        "duration": round(n / sr, 3),
    }


def _frame_f0(frame: list[int], sr: int, min_hz: float = 70.0, max_hz: float = 350.0) -> float | None:
    """Autocorrelation F0 for a short window. None if unvoiced."""
    import numpy as np
    x = np.asarray(frame, dtype=np.float64)
    n = x.size
    if n < 32:
        return None
    x = x - x.mean()
    energy = float(np.dot(x, x))
    if energy < 1e6:
        return None
    min_lag = max(2, int(sr / max_hz))
    max_lag = min(n - 2, int(sr / min_hz))
    if max_lag <= min_lag:
        return None
    corr = np.correlate(x, x, mode="full")
    mid = n - 1
    segment = corr[mid + min_lag : mid + max_lag + 1]
    if segment.size == 0:
        return None
    best_i = int(segment.argmax())
    best = float(segment[best_i])
    best_lag = min_lag + best_i
    if best / energy < 0.3:
        return None
    return sr / best_lag


def f0_stats(samples: list[int], sr: int) -> dict:
    import numpy as np
    win = int(sr * 0.04)
    hop = int(sr * 0.02)
    x = np.asarray(samples, dtype=np.float64)
    pitches = []
    for i in range(0, x.size - win + 1, hop):
        f0 = _frame_f0(x[i : i + win], sr)
        if f0:
            pitches.append(f0)
    if not pitches:
        return {"f0_median_hz": None, "f0_count": 0}
    pitches.sort()
    mid = pitches[len(pitches) // 2]
    return {"f0_median_hz": round(mid, 1), "f0_count": len(pitches)}


def gender_from_f0(f0_median: float | None) -> tuple[str, float]:
    """Return (M|F|unknown, confidence). Presentation only, not identity."""
    if f0_median is None:
        return "unknown", 0.0
    if f0_median >= 180:
        conf = min(0.95, 0.55 + (f0_median - 180) / 200)
        return "F", round(conf, 2)
    if f0_median <= 145:
        conf = min(0.95, 0.55 + (145 - f0_median) / 200)
        return "M", round(conf, 2)
    # ambiguous mid range
    if f0_median >= 165:
        return "F", 0.45
    if f0_median <= 155:
        return "M", 0.45
    return "unknown", 0.3


def pace_and_timbre(samples: list[int], sr: int) -> dict:
    n = len(samples)
    if n == 0:
        return {"pace": "unspecified", "timbre": "unspecified", "energy": "low"}
    # Onset-like rate from short-term energy rises
    frame = max(1, int(sr * 0.02))
    energies = []
    for i in range(0, n - frame + 1, frame):
        chunk = samples[i : i + frame]
        energies.append(math.sqrt(sum(x * x for x in chunk) / len(chunk)))
    rises = 0
    for a, b in zip(energies, energies[1:]):
        if b > a * 1.6 and b > 800:
            rises += 1
    onsets_per_s = rises / max(0.1, n / sr)
    if onsets_per_s >= 4.5:
        pace = "brisk"
    elif onsets_per_s <= 2.2:
        pace = "measured"
    else:
        pace = "moderate"
    # Spectral centroid via a cheap Goertzel-ish band energy split
    # Use zero-crossing rate as a brightness proxy (works on 10 s speech).
    zc = 0
    for a, b in zip(samples, samples[1:]):
        if (a >= 0) != (b >= 0):
            zc += 1
    zcr = zc / n * sr  # crossings per second
    if zcr >= 1800:
        timbre = "bright"
    elif zcr <= 900:
        timbre = "warm"
    else:
        timbre = "clear"
    rms = math.sqrt(sum(x * x for x in samples) / n)
    if rms >= 4000:
        energy = "high"
    elif rms <= 1500:
        energy = "low"
    else:
        energy = "medium"
    return {
        "pace": pace,
        "timbre": timbre,
        "energy": energy,
        "onsets_per_s": round(onsets_per_s, 2),
        "zcr": round(zcr, 1),
    }


def age_band_from_cues(f0_median: float | None, zcr: float | None) -> str:
    """Very approximate presentation band; overridden by a classifier when present."""
    if f0_median is None:
        return "adult"
    # Extreme high F0 + bright zcr can read as youthful; very low F0 as older.
    if f0_median >= 220 and (zcr or 0) >= 1600:
        return "youth"
    if f0_median <= 110:
        return "older"
    return "adult"


def dsp_traits(path: Path) -> dict:
    sr, samples = read_wav_mono_16(path)
    quality = quality_metrics(samples, sr)
    f0 = f0_stats(samples, sr)
    gender, gconf = gender_from_f0(f0.get("f0_median_hz"))
    style = pace_and_timbre(samples, sr)
    age = age_band_from_cues(f0.get("f0_median_hz"), style.get("zcr"))
    return {
        "quality": quality,
        "f0_median_hz": f0.get("f0_median_hz"),
        "gender": gender,
        "gender_confidence": gconf,
        "gender_presentation": gender,
        "age_band": age,
        "age_range": age,
        "pace": style["pace"],
        "timbre": style["timbre"],
        "energy": style["energy"],
        "onsets_per_s": style.get("onsets_per_s"),
        "zcr": style.get("zcr"),
    }


def _whisper_model(model_name: str = DEFAULT_WHISPER_MODEL):
    from faster_whisper import WhisperModel  # type: ignore

    cache = getattr(_whisper_model, "_model", None)
    if cache is None or cache[0] != model_name:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _whisper_model._model = (model_name, model)
    else:
        model = cache[1]
    return model


def detect_language_whisper(path: Path, model_name: str = DEFAULT_WHISPER_MODEL) -> tuple[str, float]:
    """Return (iso language, confidence) using faster-whisper on CPU."""
    from faster_whisper import decode_audio  # type: ignore

    model = _whisper_model(model_name)
    audio = decode_audio(str(path), sampling_rate=16000)
    # Use a short prefix; 10 s clips fit entirely.
    language, prob, _ = model.detect_language(audio)
    return language, float(prob)


def transcribe_language_whisper(path: Path, model_name: str = DEFAULT_WHISPER_MODEL) -> tuple[str, float, str]:
    """Language ID plus transcript so accented English is not dropped on a bad LID."""
    from faster_whisper import decode_audio  # type: ignore

    model = _whisper_model(model_name)
    audio = decode_audio(str(path), sampling_rate=16000)
    segments, info = model.transcribe(audio, beam_size=1, vad_filter=False)
    text = " ".join(seg.text for seg in segments).strip()
    return str(info.language), float(info.language_probability), text


def detect_accent_speechbrain(path: Path) -> tuple[str, float] | None:
    """Optional CommonAccent classifier. Returns None if the model is unavailable."""
    try:
        from speechbrain.inference.classifiers import EncoderClassifier  # type: ignore
    except Exception:
        return None
    clf = getattr(detect_accent_speechbrain, "_clf", None)
    if clf is None:
        try:
            clf = EncoderClassifier.from_hparams(
                source="Jzuluaga/accent-id-commonaccent_ecapa",
                savedir=str(Path("/tmp/vv-voices-models/accent-id-commonaccent_ecapa")),
                run_opts={"device": "cpu"},
            )
            detect_accent_speechbrain._clf = clf
        except Exception:
            return None
    try:
        out = clf.classify_file(str(path))
        # speechbrain returns (prob, score, index, text)
        label = str(out[3] if len(out) > 3 else out[-1])
        score = float(out[1].max().item()) if hasattr(out[1], "max") else float(out[0].max().item())
        return label.strip().lower(), round(score, 3)
    except Exception:
        return None


ENGLISH_FUNC_WORDS = {
    "the", "a", "an", "and", "to", "of", "in", "is", "it", "you", "that", "for",
    "on", "are", "with", "as", "i", "this", "be", "or", "at", "not", "have",
    "from", "but", "they", "we", "can", "good", "morning", "evening", "day",
    "also", "please", "thank", "thanks", "hello", "hi", "my", "me", "your",
    "our", "was", "were", "will", "would", "there", "here", "what", "when",
    "how", "all", "if", "so", "just", "about", "today", "bless", "god",
}


def text_looks_english(text: str) -> tuple[bool, float]:
    """Cheap function-word heuristic for Whisper transcripts."""
    import re
    words = re.findall(r"[A-Za-z']+", text or "")
    if len(words) < 4:
        return False, 0.0
    lowered = [w.lower() for w in words]
    hits = sum(1 for w in lowered if w in ENGLISH_FUNC_WORDS)
    ratio = hits / len(lowered)
    return (hits >= 3 or ratio >= 0.15), round(ratio, 3)



def effective_bandwidth_hz(samples: list[int], sr: int, rel_db: float = 45.0, bin_hz: float = 200.0) -> float:
    """Highest 200 Hz band still within rel_db of the 1-4 kHz peak.

    Speech energy lives mostly below 4 kHz, so a cumulative-energy cutoff is
    the wrong test. A sharp stop below ~7 kHz usually means a narrowband or
    heavily low-passed recording (for example an 8 or 16 kHz source).
    """
    import numpy as np
    x = np.asarray(samples, dtype=np.float64)
    if x.size < sr // 2:
        return 0.0
    x = x - x.mean()
    n = x.size
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    edges = np.arange(0.0, sr / 2.0 + bin_hz, bin_hz)
    band_f, band_p = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mask = (freqs >= a) & (freqs < b)
        if not mask.any():
            continue
        band_f.append((a + b) / 2.0)
        band_p.append(float(spec[mask].mean()))
    if not band_p:
        return 0.0
    band_f = np.asarray(band_f)
    band_p = np.asarray(band_p)
    mid = (band_f >= 1000) & (band_f <= 4000)
    ref = float(band_p[mid].max()) if mid.any() else float(band_p.max())
    floor = ref * 10 ** (-rel_db / 10.0)
    ok = np.where(band_p >= floor)[0]
    return float(band_f[ok[-1]]) if len(ok) else 0.0


def _to_float_mono_16k(path: Path, samples: list[int] | None = None, sr: int | None = None):
    import numpy as np
    from math import gcd
    from scipy.signal import resample_poly
    if samples is None or sr is None:
        sr, samples = read_wav_mono_16(path)
    x = np.asarray(samples, dtype=np.float64) / 32768.0
    if sr != 16000:
        g = gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g)
    return np.clip(x.astype(np.float32), -1.0, 1.0)


def detect_dnsmos(path: Path, samples: list[int] | None = None, sr: int | None = None) -> dict | None:
    """Microsoft DNSMOS P.835 via the official speechmos package. None if unavailable."""
    try:
        from speechmos import dnsmos
    except Exception:
        return None
    audio = _to_float_mono_16k(path, samples, sr)
    result = dnsmos.run(audio, 16000, return_df=False)
    return {
        "sig_mos": round(float(result["sig_mos"]), 3),
        "bak_mos": round(float(result["bak_mos"]), 3),
        "ovrl_mos": round(float(result["ovrl_mos"]), 3),
        "p808_mos": round(float(result["p808_mos"]), 3),
        "model": "speechmos-dnsmos-p835",
        # C50 / reverb: no lightweight established estimator is wired in.
        "c50_db": None,
    }


def measure_source_lufs(samples: list[int], sr: int) -> float | None:
    try:
        import numpy as np
        import pyloudnorm as pyln
    except Exception:
        return None
    x = np.asarray(samples, dtype=np.float64) / 32768.0
    if x.size < int(sr * 0.5):
        return None
    try:
        return round(float(pyln.Meter(sr).integrated_loudness(x)), 2)
    except Exception:
        return None


def quality_gate_reasons(
    traits: dict,
    *,
    require_dnsmos: bool = False,
    strict: bool | None = None,
) -> list[str]:
    """Return fail reasons. Empty means pass.

    Basic DSP failures always apply. Bandwidth, tighter clipping, DNSMOS, and
    pumping checks apply when strict=True (the default for real add_voices runs).
    Unit tests pass strict=False / --no-dnsmos so sine fixtures still work.
    """
    reasons: list[str] = []
    quality = traits.get("quality") or {}
    if not quality.get("ok", False):
        reasons.append(quality.get("reason") or "low_quality")
    if strict is None:
        strict = require_dnsmos
    if not strict:
        return reasons
    clip_frac = quality.get("clip_frac")
    if clip_frac is not None and float(clip_frac) > CLIP_FRAC_MAX:
        reasons.append("clipping")
    bw = traits.get("bandwidth_hz")
    if bw is not None and float(bw) < MIN_BANDWIDTH_HZ:
        reasons.append("narrow_bandwidth")
    mos = traits.get("dnsmos") or {}
    if require_dnsmos and not mos:
        reasons.append("dnsmos_missing")
    if mos:
        if mos.get("sig_mos") is not None and float(mos["sig_mos"]) < DNSMOS_SIG_MIN:
            reasons.append("dnsmos_sig")
        if mos.get("bak_mos") is not None and float(mos["bak_mos"]) < DNSMOS_BAK_MIN:
            reasons.append("dnsmos_bak")
        if mos.get("ovrl_mos") is not None and float(mos["ovrl_mos"]) < DNSMOS_OVRL_MIN:
            reasons.append("dnsmos_ovrl")
    if traits.get("would_pump"):
        reasons.append("loudness_pumping")
    return reasons


def analyze_clip(
    path: Path,
    *,
    lang_detector: Callable[[Path], tuple] | None = None,
    use_whisper: bool = True,
    use_accent: bool = True,
    use_dnsmos: bool = True,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
) -> dict:
    traits = dsp_traits(path)
    sr, samples = read_wav_mono_16(path)
    traits["bandwidth_hz"] = round(effective_bandwidth_hz(samples, sr), 1)
    lufs = measure_source_lufs(samples, sr)
    if lufs is not None:
        traits["source_lufs"] = lufs
    traits["dnsmos"] = None
    traits["would_pump"] = False
    if use_dnsmos:
        traits["dnsmos"] = detect_dnsmos(path, samples, sr)
    bak = (traits.get("dnsmos") or {}).get("bak_mos")
    snr = (traits.get("quality") or {}).get("snr_db")
    if lufs is not None:
        try:
            from voice_loudness import would_pump
        except ImportError:
            from pathlib import Path as _P
            import sys as _sys
            _scripts = str(_P(__file__).resolve().parent)
            if _scripts not in _sys.path:
                _sys.path.insert(0, _scripts)
            from voice_loudness import would_pump
        traits["would_pump"] = bool(would_pump(lufs, bak_mos=bak, snr_db=snr, bak_min=PUMP_BAK_MIN))
    language, lang_conf, transcript = "und", 0.0, ""
    detector = lang_detector
    if detector is None and use_whisper:
        detector = lambda p: transcribe_language_whisper(p, whisper_model)
    if detector is not None:
        result = detector(path)
        if result is not None and len(result) >= 2:
            language, lang_conf = result[0], result[1]
            if len(result) >= 3:
                transcript = result[2] or ""
    looks, look_ratio = text_looks_english(transcript)
    traits["language"] = language
    traits["language_confidence"] = round(float(lang_conf), 3)
    traits["text_is_english"] = bool(looks)
    traits["text_english_ratio"] = look_ratio
    # Transcript is used in-process only; save_cache strips it so we never
    # persist donation prompt text.
    if transcript:
        traits["transcript"] = transcript
    traits["accent"] = "unspecified"
    traits["accent_confidence"] = 0.0
    if use_accent:
        acc = detect_accent_speechbrain(path)
        if acc:
            traits["accent"], traits["accent_confidence"] = acc[0], acc[1]
    return traits


def is_english(traits: dict, min_conf: float = LANG_MIN_CONF) -> bool:
    """Keep English, including accented clips Whisper mis-tags at low confidence."""
    lang = (traits.get("language") or "").lower()
    conf = float(traits.get("language_confidence") or 0)
    looks = bool(traits.get("text_is_english"))
    text = traits.get("transcript") or ""
    if text and not looks:
        looks, _ = text_looks_english(text)
    if lang in {"en", "english"} and conf >= min_conf:
        return True
    if looks and lang in {"en", "english"}:
        return True
    # e.g. an English greeting tagged as tl/fil at 0.645
    if looks and conf < 0.85:
        return True
    return False


def is_usable(
    traits: dict,
    min_conf: float = LANG_MIN_CONF,
    english_only: bool = True,
    *,
    require_dnsmos: bool = False,
    strict: bool | None = None,
) -> bool:
    if quality_gate_reasons(traits, require_dnsmos=require_dnsmos, strict=strict):
        return False
    if english_only and not is_english(traits, min_conf):
        return False
    return True
