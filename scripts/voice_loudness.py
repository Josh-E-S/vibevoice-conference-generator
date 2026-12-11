#!/usr/bin/env python3
"""EBU R128 loudness helpers built on ffmpeg loudnorm / ebur128.

Target (matches the Voice Library Aggregator loudness, with tighter true-peak):
  integrated loudness  -20 LUFS  (±1 LU accepted)
  true peak            <= -1.5 dBTP

Processing uses two-pass ffmpeg loudnorm with TP=-2.0 dBTP so AAC previews
keep a little headroom and do not clip after encoding. Linear gain is
preferred (linear=true) to avoid noise-floor pumping. Clips that would need
a large boost are rejected by the quality gate, not over-amplified here.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

TARGET_LUFS = -20.0
LUFS_TOLERANCE = 1.0
SPEC_TRUE_PEAK_DBTP = -1.5
# Slightly stricter than the published ceiling so AAC encodes stay <= -1.5 dBTP.
LOUDNORM_TRUE_PEAK_DBTP = -2.0
LOUDNORM_LRA = 11.0
MAX_LINEAR_BOOST_DB = 12.0
HARD_MAX_BOOST_DB = 15.0

LEGACY_LIBRARY_NAMES = frozenset({
    "Josh", "Cylinder", "Statesman", "Novella", "Eyre",
    "Ishmael", "Traveller", "Dublin", "Badger", "Meadow",
    "Abbey", "Avonlea", "Sunshine",
    "Cherry", "Chicago", "Janus", "Starchild",
})


class LoudnessError(RuntimeError):
    pass


def _ffmpeg(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    if not shutil.which("ffmpeg"):
        raise LoudnessError("ffmpeg is required for loudness measurement and normalization")
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *args],
        check=check,
        capture_output=True,
        text=True,
    )


def measure_loudness(path: Path) -> dict:
    """Return integrated LUFS and true peak (dBTP) via ffmpeg ebur128=peak=true."""
    path = Path(path)
    if not path.is_file():
        raise LoudnessError(f"missing audio file: {path}")
    proc = _ffmpeg("-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-", check=False)
    txt = (proc.stderr or "") + (proc.stdout or "")
    if proc.returncode != 0 and "Summary:" not in txt:
        raise LoudnessError(f"ebur128 failed for {path.name}: {txt[-300:]}")
    summary = txt[txt.rfind("Summary:"):] if "Summary:" in txt else txt
    integ = re.findall(r"I:\s*([-+]?\d+(?:\.\d*)?)\s*LUFS", summary)
    true_peak = None
    m = re.search(r"True peak:\s*Peak:\s*([-+]?\d+(?:\.\d*)?)\s*dBFS", summary, re.S)
    if m:
        true_peak = float(m.group(1))
    else:
        peaks = re.findall(r"Peak:\s*([-+]?\d+(?:\.\d*)?)\s*dBFS", summary)
        if peaks:
            true_peak = float(peaks[-1])
    if not integ:
        raise LoudnessError(f"could not parse integrated loudness for {path.name}")
    lufs = float(integ[-1])
    return {
        "lufs": round(lufs, 2),
        "true_peak_dbtp": round(true_peak, 2) if true_peak is not None else None,
        "in_spec": in_spec(lufs, true_peak),
    }


def in_spec(lufs: float | None, true_peak_dbtp: float | None) -> bool:
    if lufs is None or true_peak_dbtp is None:
        return False
    return abs(lufs - TARGET_LUFS) <= LUFS_TOLERANCE and true_peak_dbtp <= SPEC_TRUE_PEAK_DBTP + 1e-6


def required_gain_db(lufs: float, target: float = TARGET_LUFS) -> float:
    return target - lufs


def would_pump(
    lufs: float,
    *,
    bak_mos: float | None = None,
    snr_db: float | None = None,
    bak_min: float = 3.2,
) -> bool:
    """True when reaching -20 LUFS would over-boost a noisy/quiet clip."""
    gain = required_gain_db(lufs)
    if gain > HARD_MAX_BOOST_DB:
        return True
    if gain > MAX_LINEAR_BOOST_DB:
        if bak_mos is not None and bak_mos < bak_min:
            return True
        if snr_db is not None and snr_db < 15.0:
            return True
        if bak_mos is None and snr_db is None:
            # No quality evidence that the floor is clean — do not boost this much.
            return True
    return False


def _parse_loudnorm_json(text: str) -> dict:
    start = text.rfind("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise LoudnessError(f"loudnorm did not print JSON: {text[-400:]}")
    return json.loads(text[start : end + 1])


def loudnorm_two_pass(
    src: Path,
    dest: Path,
    *,
    target_i: float = TARGET_LUFS,
    target_tp: float = LOUDNORM_TRUE_PEAK_DBTP,
    target_lra: float = LOUDNORM_LRA,
    sample_rate: int = 24000,
) -> dict:
    """Two-pass ffmpeg loudnorm to dest as 24 kHz mono 16-bit WAV."""
    src = Path(src)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    first = _ffmpeg(
        "-i", str(src),
        "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
        check=False,
    )
    txt = (first.stderr or "") + (first.stdout or "")
    if first.returncode != 0 and "{" not in txt:
        raise LoudnessError(f"loudnorm pass 1 failed: {txt[-300:]}")
    stats = _parse_loudnorm_json(txt)
    measured_i = stats["input_i"]
    af = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    tmp = dest.with_suffix(".loudnorm.tmp.wav")
    second = _ffmpeg(
        "-y", "-i", str(src),
        "-ac", "1", "-ar", str(sample_rate),
        "-af", af,
        "-c:a", "pcm_s16le",
        str(tmp),
        check=False,
    )
    if second.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        err = (second.stderr or "")[-300:]
        raise LoudnessError(f"loudnorm pass 2 failed: {err}")
    tmp.replace(dest)
    measured = measure_loudness(dest)
    measured["input_lufs"] = float(measured_i)
    measured["required_gain_db"] = round(required_gain_db(float(measured_i)), 2)
    return measured
