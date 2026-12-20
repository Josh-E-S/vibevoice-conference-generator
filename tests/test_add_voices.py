"""Tests for the consented voice-library adder."""
from __future__ import annotations

import json
import struct
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import add_voices as av  # noqa: E402
import voice_analyze as va  # noqa: E402


def write_sine_wav(path: Path, seconds: float = 10.0, sr: int = 24000, freq: int = 180, amp: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        half = max(1, sr // (freq * 2))
        for i in range(n):
            sample = amp if (i // half) % 2 == 0 else -amp
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return path


def write_quiet_wav(path: Path, seconds: float = 10.0, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n)
    return path


def test_refuses_tier_b_by_default():
    with pytest.raises(av.SourceNotAllowed, match="tier B"):
        av.assert_source_allowed("vctk")
    with pytest.raises(av.SourceNotAllowed, match="tier B"):
        av.assert_source_allowed("librivox")
    with pytest.raises(av.SourceNotAllowed, match="tier B"):
        av.assert_source_allowed("libritts-r")


def test_refuses_tier_c_even_with_override():
    with pytest.raises(av.SourceNotAllowed, match="excluded"):
        av.assert_source_allowed("ears", allow_tier_b=True)
    with pytest.raises(av.SourceNotAllowed, match="excluded"):
        av.assert_source_allowed("common-voice", allow_tier_b=True)
    with pytest.raises(av.SourceNotAllowed, match="excluded"):
        av.assert_source_allowed("expresso", allow_tier_b=True)


def test_allows_unmute_and_optional_tier_b_override():
    meta = av.assert_source_allowed("unmute-donations")
    assert meta["tier"] == "a"
    assert av.assert_source_allowed("voice-library")["tier"] == "a"
    assert av.assert_source_allowed("vctk", allow_tier_b=True)["tier"] == "b"


def test_skips_used_and_denylisted_ids(tmp_path: Path):
    cache = tmp_path / "donations"
    write_sine_wav(cache / "0a67.wav", freq=160)
    write_sine_wav(cache / "1410.wav", freq=220)
    write_sine_wav(cache / "1dd0.wav", freq=280)
    write_sine_wav(cache / "0a67_enhanced.wav", freq=160)
    rows = av.list_unmute_from_cache(cache)
    assert {r["raw_id"] for r in rows} == {"0a67", "1410", "1dd0"}
    # Prefer the enhanced file when both exist (unless quality says otherwise).
    row067 = next(r for r in rows if r["raw_id"] == "0a67")
    assert row067["path"].name == "0a67_enhanced.wav"
    used = {"unmute:0a67"}
    denied = {"unmute:1410"}
    available = av.filter_available(rows, used, denied, min_seconds=8.0)
    assert [r["speaker_id"] for r in available] == ["unmute:1dd0"]


def test_skips_too_short(tmp_path: Path):
    cache = tmp_path / "donations"
    write_sine_wav(cache / "aaaa.wav", seconds=3.0)
    write_sine_wav(cache / "bbbb.wav", seconds=10.0)
    rows = av.list_unmute_from_cache(cache)
    available = av.filter_available(rows, set(), set(), min_seconds=8.0)
    assert [r["raw_id"] for r in available] == ["bbbb"]


def test_name_pool_avoids_existing():
    taken = {"Josh", "Harbor", "Abbey"}
    assert av.pick_library_name(taken) == "Yukon"
    assert av.pick_library_name(set(), required="Jenny") == "Jenny"
    with pytest.raises(ValueError, match="already in the library"):
        av.pick_library_name({"Jenny"}, required="Jenny")


def test_pick_diverse_covers_gender_and_accent():
    candidates = [
        {"speaker_id": "a", "gender": "F", "accent": "british", "age_band": "adult", "timbre": "warm", "pace": "measured"},
        {"speaker_id": "b", "gender": "F", "accent": "british", "age_band": "adult", "timbre": "warm", "pace": "measured"},
        {"speaker_id": "c", "gender": "M", "accent": "irish", "age_band": "older", "timbre": "dark", "pace": "brisk"},
        {"speaker_id": "d", "gender": "M", "accent": "american", "age_band": "youth", "timbre": "bright", "pace": "moderate"},
    ]
    picked = av.pick_diverse(candidates, 3)
    genders = {p["gender"] for p in picked}
    accents = {p["accent"] for p in picked}
    assert "F" in genders and "M" in genders
    assert len(accents) >= 2


def test_prepare_writes_24k_mono(tmp_path: Path):
    src = write_sine_wav(tmp_path / "src.wav", seconds=10.0, sr=48000, freq=200)
    wav = tmp_path / "out" / "Harbor.wav"
    m4a = tmp_path / "out" / "Harbor.m4a"
    info = av.prepare_reference_and_preview(src, wav, m4a, min_seconds=8.0)
    assert 8.0 <= info["duration"] <= 10.5
    with wave.open(str(wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        assert wf.getsampwidth() == 2
    assert m4a.exists() and m4a.stat().st_size > 1000
    from voice_loudness import measure_loudness
    m = measure_loudness(wav)
    assert m["in_spec"], m
    prev = measure_loudness(m4a)
    assert prev["true_peak_dbtp"] is not None and prev["true_peak_dbtp"] <= -1.5, prev


def test_cli_dry_run_and_refuse_vctk(tmp_path: Path, capsys):
    cache = tmp_path / "donations"
    write_sine_wav(cache / "0a67.wav")
    write_sine_wav(cache / "1410.wav")
    rc = av.main(["--source", "vctk", "--cache-dir", str(cache)])
    assert rc == 2
    assert "tier B" in capsys.readouterr().err

    rc = av.main([
        "--source", "unmute-donations",
        "--cache-dir", str(cache),
        "--count", "2",
        "--all-languages",
        "--no-whisper",
        "--no-accent",
        "--no-dnsmos",
        "--analysis-cache", str(tmp_path / "cache.json"),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "picked=2" in out
    assert "dry run" in out
    assert "unmute:0a67" in out


def test_default_source_falls_back_without_catalog(tmp_path: Path):
    assert av.resolve_default_source(tmp_path / "missing") == "unmute-donations"
    ready = tmp_path / "ready"
    (ready / "catalog.json").parent.mkdir(parents=True, exist_ok=True)
    (ready / "catalog.json").write_text('{"voices": []}\n')
    assert av.resolve_default_source(ready) == "voice-library"


def _library_fixture(root: Path) -> Path:
    """Tiny aggregator catalog covering cleared, denied, and usage filters."""
    root.mkdir(parents=True, exist_ok=True)
    voices = root / "voices"
    catalog_ids = ["ok_en", "ok_jenny", "not_cleared", "training_only", "denied_one", "dup_unmute"]
    (root / "catalog.json").write_text(json.dumps({"voices": catalog_ids}) + "\n")
    (root / "denylist.json").write_text(json.dumps({"ids": ["denied_one"]}) + "\n")

    def meta(name, **kwargs):
        d = voices / name
        write_sine_wav(d / "reference.wav", freq=200)
        payload = {
            "id": name,
            "status": "cleared",
            "usage": "one_to_one",
            "license": "CC0 1.0",
            "attribution": f"attribution for {name}",
            "source_url": f"https://example.invalid/{name}.wav",
            "traits": {
                "language": "en",
                "accent": "ireland",
                "gender_presentation": "F",
                "age_range": "adult",
                "timbre": ["warm"],
                "pace": "measured",
                "energy": "medium",
                "style_tags": ["Conversational"],
            },
        }
        payload.update(kwargs)
        (d / "meta.json").write_text(json.dumps(payload, indent=2) + "\n")

    meta("ok_en")
    meta(
        "ok_jenny",
        attribution="Jenny (Dioco)",
        required_name="Jenny",
        license="Jenny TTS custom (commercial OK; UI must be named Jenny / Jenny (Dioco))",
        traits={
            "language": "en",
            "accent": "ireland",
            "gender_presentation": "F",
            "age_range": "adult",
            "timbre": ["bright"],
            "pace": "moderate",
            "energy": "medium",
            "style_tags": ["Irish"],
        },
    )
    meta("not_cleared", status="pending")
    meta("training_only", usage="training")
    meta("denied_one")
    meta(
        "dup_unmute",
        source_url="https://huggingface.co/kyutai/tts-voices/blob/main/voice-donations/0a67.wav",
        upstream_id="unmute:0a67",
        attribution="Unmute Voice Donation Project (https://unmute.sh/voice-donation)",
    )
    return root


def test_voice_library_imports_only_cleared_one_to_one(tmp_path: Path):
    root = _library_fixture(tmp_path / "voice-library")
    rows = av.list_voice_library(root)
    ids = {r["raw_id"] for r in rows}
    assert "ok_en" in ids
    assert "ok_jenny" in ids
    assert "dup_unmute" in ids
    assert "not_cleared" not in ids
    assert "training_only" not in ids
    assert "denied_one" not in ids


def test_voice_library_attribution_is_verbatim(tmp_path: Path):
    root = _library_fixture(tmp_path / "voice-library")
    rows = {r["raw_id"]: r for r in av.list_voice_library(root)}
    assert rows["ok_jenny"]["attribution"] == "Jenny (Dioco)"
    assert rows["ok_en"]["attribution"] == "attribution for ok_en"
    assert rows["ok_jenny"]["required_name"] == "Jenny"
    tags = av.tags_from_traits(rows["ok_jenny"])
    assert "Irish" in tags or "Ireland" in tags


def test_voice_library_skips_upstream_already_in_used(tmp_path: Path):
    root = _library_fixture(tmp_path / "voice-library")
    rows = av.list_voice_library(root)
    used = {
        "speakers": [{
            "library_name": "Harbor",
            "speaker_id": "unmute:0a67",
            "source_url": "https://huggingface.co/kyutai/tts-voices/resolve/main/voice-donations/0a67_enhanced.wav",
        }]
    }
    available = av.filter_available(rows, used, set(), min_seconds=8.0)
    ids = {r["raw_id"] for r in available}
    assert "dup_unmute" not in ids
    assert "ok_en" in ids


def test_english_filter_and_quality(tmp_path: Path):
    cache = tmp_path / "donations"
    write_sine_wav(cache / "0a67.wav", freq=180)
    write_sine_wav(cache / "1410.wav", freq=200)
    write_quiet_wav(cache / "2222.wav")
    rows = av.list_unmute_from_cache(cache)

    def fake_lang(path: Path):
        return ("fr", 0.99) if path.stem == "1410" else ("en", 0.96)

    kept, stats = av.attach_analysis(
        rows,
        tmp_path / "analysis.json",
        english_only=True,
        min_conf=0.75,
        lang_detector=fake_lang,
        use_whisper=False,
        use_accent=False,
        use_dnsmos=False,
    )
    ids = {r["raw_id"] for r in kept}
    assert "0a67" in ids
    assert "1410" not in ids  # French
    assert "2222" not in ids  # too quiet
    assert stats["english"] >= 1
    assert stats["non_english"] >= 1
    assert stats["low_quality"] >= 1
    # Second run should hit the cache.
    kept2, stats2 = av.attach_analysis(
        rows,
        tmp_path / "analysis.json",
        english_only=True,
        lang_detector=fake_lang,
        use_whisper=False,
        use_accent=False,
        use_dnsmos=False,
    )
    assert stats2["cached"] >= 3
    assert {r["raw_id"] for r in kept2} == ids


def test_tags_from_traits_and_identity_keys():
    tags = av.tags_from_traits({
        "accent": "england",
        "timbre": "warm",
        "pace": "measured",
        "style_tags": ["Conversational"],
        "age_band": "youth",
    })
    assert "Conversational" in tags
    assert "British" in tags
    assert "Warm" in tags or "Youthful" in tags
    keys = av.identity_keys({
        "speaker_id": "voice-library:vl1",
        "source_url": "https://huggingface.co/kyutai/tts-voices/resolve/main/voice-donations/0a67_enhanced.wav",
        "upstream_id": "",
    })
    assert "unmute:0a67" in keys
    assert "voice-library:vl1" in keys


def test_gender_from_f0():
    assert va.gender_from_f0(210)[0] == "F"
    assert va.gender_from_f0(110)[0] == "M"
    assert va.gender_from_f0(None)[0] == "unknown"


def test_anonymizes_named_unmute_donations_and_dedupes(tmp_path: Path):
    cache = tmp_path / "donations"
    write_sine_wav(cache / "DonorName.wav", freq=160)
    write_sine_wav(cache / "DonorName_enhanced.wav", freq=160)
    rows = av.list_unmute_from_cache(cache)
    assert len(rows) == 1
    row = rows[0]
    expected = av.opaque_unmute_id("DonorName")
    assert expected == hashlib_id()
    assert row["raw_id"] == expected
    assert row["speaker_id"] == f"unmute:{expected}"
    assert "Donor" not in row["raw_id"]
    assert row["source_url"] == ""
    public = {k: v for k, v in row.items() if k not in {"path", "_origin_stem"}}
    dumped = json.dumps(public)
    assert "DonorName" not in dumped
    assert row["content_sha256"]
    assert row["url_fingerprints"]
    # Denylist of the official stem (in-memory) still works.
    assert av.filter_available(rows, set(), {"DonorName"}, min_seconds=8.0) == []
    assert av.filter_available(rows, set(), {row["speaker_id"]}, min_seconds=8.0) == []
    # A later voice-library import of the same clip (identifying URL) is skipped.
    lib_row = {
        "speaker_id": "voice-library:other",
        "upstream_id": "",
        "source_url": "https://huggingface.co/kyutai/tts-voices/resolve/main/voice-donations/DonorName_enhanced.wav",
    }
    used = {"speakers": [{
        "library_name": "Harbor",
        "speaker_id": row["speaker_id"],
        "source_url": "",
        "content_sha256": row["content_sha256"],
        "url_fingerprints": row["url_fingerprints"],
    }]}
    assert av.already_imported(lib_row, used)


def hashlib_id() -> str:
    return av.opaque_unmute_id("DonorName")


def test_english_text_fallback_for_mistagged_lid():
    # Whisper often tags short English greetings as another language at ~0.65.
    traits = {
        "language": "tl",
        "language_confidence": 0.645,
        "transcript": "Good day, good morning, good evening, and also God bless you.",
        "quality": {"ok": True},
    }
    looks, _ = va.text_looks_english(traits["transcript"])
    assert looks
    assert va.is_english(traits, min_conf=0.75)
    assert va.is_usable(traits, min_conf=0.75, english_only=True)
    # High-confidence non-English without English text stays out.
    french = {
        "language": "fr",
        "language_confidence": 0.99,
        "transcript": "Bonjour comment allez vous aujourd hui",
        "text_is_english": False,
        "quality": {"ok": True},
    }
    assert not va.is_english(french, min_conf=0.75)


def test_silence_uses_pauses_not_crest_factor(tmp_path: Path):
    """Normal speech crest factor should not be flagged; long pauses should."""
    sr = 24000
    # Square-ish bursts with tiny gaps: many low samples, almost no pauses.
    speechy = tmp_path / "speechy.wav"
    n = sr * 10
    samples = []
    for i in range(n):
        # 25 ms on / 5 ms very low (not an 80 ms pause)
        cycle = sr // 40  # 25 ms
        if (i % (cycle + sr // 200)) < cycle:
            samples.append(8000 if (i // 20) % 2 == 0 else -8000)
        else:
            samples.append(50)
    with wave.open(str(speechy), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    from voice_analyze import quality_metrics, read_wav_mono_16
    sr1, smp = read_wav_mono_16(speechy)
    q = quality_metrics(smp, sr1)
    assert q["ok"], q

    # Half the clip is an 80+ ms (actually 5 s) pause.
    paused = tmp_path / "paused.wav"
    samples2 = [8000 if (i // 20) % 2 == 0 else -8000 for i in range(n)]
    samples2[sr * 2 : sr * 8] = [20] * (sr * 6)  # 6 s pause
    with wave.open(str(paused), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples2))
    sr2, smp2 = read_wav_mono_16(paused)
    q2 = quality_metrics(smp2, sr2)
    assert not q2["ok"]
    assert "too_much_silence" in q2["reason"]


def test_prepare_keeps_audio_after_mid_pause(tmp_path: Path):
    """A pause in the middle must not be treated as the end of the clip."""
    sr = 24000
    n = sr * 10
    samples = [8000 if (i // 20) % 2 == 0 else -8000 for i in range(n)]
    # 400 ms pause around 2 s (well above the 150 ms stop_silence).
    samples[sr * 2 : sr * 2 + int(sr * 0.4)] = [0] * int(sr * 0.4)
    src = tmp_path / "midpause.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    dest = tmp_path / "out.wav"
    preview = tmp_path / "out.m4a"
    result = av.prepare_reference_and_preview(src, dest, preview)
    assert result["duration"] >= 8.0
    assert dest.exists() and dest.stat().st_size > 1000


def test_quality_gate_reasons_thresholds():
    from voice_analyze import quality_gate_reasons
    ok = {
        "quality": {"ok": True, "clip_frac": 0.0, "snr_db": 20, "reason": ""},
        "bandwidth_hz": 9000,
        "dnsmos": {"sig_mos": 3.4, "bak_mos": 4.0, "ovrl_mos": 3.2},
        "would_pump": False,
    }
    assert quality_gate_reasons(ok, require_dnsmos=True) == []
    bad_mos = dict(ok, dnsmos={"sig_mos": 3.4, "bak_mos": 4.0, "ovrl_mos": 2.7})
    assert "dnsmos_ovrl" in quality_gate_reasons(bad_mos, require_dnsmos=True)
    narrow = dict(ok, bandwidth_hz=4000)
    assert "narrow_bandwidth" in quality_gate_reasons(narrow, require_dnsmos=True)
    pump = dict(ok, would_pump=True)
    assert "loudness_pumping" in quality_gate_reasons(pump, require_dnsmos=True)
    missing = dict(ok)
    missing.pop("dnsmos")
    assert "dnsmos_missing" in quality_gate_reasons(missing, require_dnsmos=True)
    assert quality_gate_reasons(missing, require_dnsmos=False) == []
    assert quality_gate_reasons(bad_mos, require_dnsmos=False, strict=False) == []


def test_would_pump_rejects_large_boosts():
    from voice_loudness import would_pump
    assert not would_pump(-27.0, bak_mos=4.0, snr_db=25)
    assert would_pump(-36.0, bak_mos=4.5, snr_db=30)
    assert would_pump(-33.0, bak_mos=2.8)
    assert would_pump(-33.0)
    assert not would_pump(-33.0, bak_mos=3.5, snr_db=25)


def test_check_voice_levels_warns_legacy_fails_new(tmp_path: Path):
    import check_voice_levels as chk
    from voice_loudness import loudnorm_two_pass

    root = tmp_path / "repo"
    previews = root / "public" / "voices"
    refs = root / "voices" / "references"
    previews.mkdir(parents=True)
    refs.mkdir(parents=True)
    write_sine_wav(previews / "Josh.wav", seconds=10.0, amp=20000)
    src = write_sine_wav(tmp_path / "src.wav", seconds=10.0, amp=8000)
    loudnorm_two_pass(src, refs / "Harbor.wav")
    report = chk.run(root)
    by_name = {r["name"]: r for r in report["results"]}
    assert by_name["Josh"]["legacy"] is True
    assert by_name["Josh"]["status"] == "warn"
    assert by_name["Harbor"]["legacy"] is False
    assert by_name["Harbor"]["status"] == "ok"
    assert report["ok"] is True
    write_sine_wav(refs / "Piedmont.wav", seconds=10.0, amp=20000)
    report2 = chk.run(root)
    assert report2["ok"] is False
    statuses = {r["name"]: r["status"] for r in report2["results"]}
    assert statuses["Piedmont"] == "fail"


def test_voice_library_accepts_top_level_catalog_list(tmp_path: Path):
    root = _library_fixture(tmp_path / "voice-library")
    catalog = json.loads((root / "catalog.json").read_text())
    (root / "catalog.json").write_text(json.dumps(catalog["voices"]) + "\n")
    ids = {r["raw_id"] for r in av.list_voice_library(root)}
    assert "ok_en" in ids
    assert "not_cleared" not in ids
    assert "training_only" not in ids


def test_voice_library_carries_content_sha_for_overlap(tmp_path: Path):
    root = _library_fixture(tmp_path / "voice-library")
    meta_path = root / "voices" / "ok_en" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["content_sha256"] = "abc123"
    meta_path.write_text(json.dumps(meta))
    rows = {r["raw_id"]: r for r in av.list_voice_library(root)}
    assert rows["ok_en"]["content_sha256"] == "abc123"
    used = {"speakers": [{"library_name": "Harbor", "speaker_id": "unmute:ffff", "content_sha256": "abc123"}]}
    assert av.already_imported(rows["ok_en"], used)
