#!/usr/bin/env python3
"""Add consented reference voices to the Chorus / VibeVoice conference library.

Default source: the master vetted library at /workspace/voice-library when
its catalog.json is present; otherwise the Kyutai Unmute Voice Donation
Project (CC0). Donors to Unmute explicitly consented to public TTS use and
were warned that their voice may be replicated.

Sources that are only licensed for commercial training (LibriVox, LibriTTS,
VCTK, …) are refused unless --allow-tier-b is passed, which is not
appropriate for one-to-one library voices.

See voices/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
VOICES_DIR = ROOT / "voices"
USED_PATH = VOICES_DIR / "used_speakers.json"
DENY_PATH = VOICES_DIR / "denylist.json"
ATTRIB_PATH = VOICES_DIR / "VOICES.md"
REF_DIR = VOICES_DIR / "references"
PREVIEW_DIR = ROOT / "public" / "voices"
CACHE_PATH = VOICES_DIR / "analysis_cache.json"
APP_PY = ROOT / "app.py"
MODAL_VOICES = ROOT / "backend_modal" / "voices"
VOICE_LIBRARY_ROOT = Path("/workspace/voice-library")

TARGET_SR = 24000
PREVIEW_BITRATE = "32k"
MIN_SECONDS = 8.0
MAX_SECONDS = 60.0
LANG_MIN_CONF = 0.75

# Display names in the existing library style (place / quality nouns).
# Never use a donor's real name, a celebrity, or a required-name voice (Jenny)
# except when the license demands it.
NAME_POOL = [
    # Piedmont and Linden were retired in batch 1 (quality replacements) and
    # stay reserved so a later batch does not reuse them for a different voice.
    "Harbor", "Yukon", "Fen", "Prairie", "Cedar",
    "Quill", "Solstice", "Beacon", "Marlow", "Keel", "Thistle", "Ember",
    "Sierra", "Cove", "Wren", "Flint", "Lotus", "Bramble", "Mirth",
    "Nimbus", "Pebble", "Sable", "Vesper", "Willow", "Alder", "Briar",
    "Cinder", "Dune", "Fjord", "Grove", "Hazel", "Inlet", "Jasper",
    "Kestrel", "Lagoon", "Moss", "North", "Orchard", "Petal", "Ridge",
    "Spruce", "Tide", "Umber", "Vale", "Wharf", "Yarrow", "Zephyr",
]

COLOR_POOL = [
    "#3D6B8C", "#C47B5A", "#5B7F4E", "#8B5E7A", "#4A8B8C", "#B86A3D",
    "#6A6FA8", "#9A7A3C", "#3F7A6A", "#A85B5B", "#5C6E8A", "#7A8B3E",
    "#8C4E5C", "#4E6F9A", "#A07040", "#5A8A7A",
]

TIER_A = "a"
TIER_B = "b"
TIER_C = "c"

# License- or source-required preset names for aggregator ids.
REQUIRED_LIBRARY_NAMES = {
    "dioco-irish-en-0001": "Jenny (Dioco)",
    "de-donor-0001": "Thorsten",
}

UNMUTE_DONATION_ATTRIBUTION = "Unmute Voice Donation Project (https://unmute.sh/voice-donation)"


def _default_library_attribution(raw_id: str, meta: dict) -> str:
    """Attribution when the catalog leaves it null. Never includes donor identity."""
    if raw_id.startswith("kyutai-donor-"):
        return UNMUTE_DONATION_ATTRIBUTION
    if raw_id == "de-donor-0001":
        return "Thorsten (Thorsten-Voice dataset, CC0 1.0)"
    return ""


SOURCES = {
    "voice-library": {
        "tier": TIER_A,
        "license": "per-voice (from catalog)",
        "attribution": "per-voice (verbatim from meta.json)",
        "id_namespace": "voice-library",
        "root": str(VOICE_LIBRARY_ROOT),
    },
    "unmute-donations": {
        "tier": TIER_A,
        "license": "CC0 1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "Unmute Voice Donation Project (https://unmute.sh/voice-donation)",
        "repo": "kyutai/tts-voices",
        "prefix": "voice-donations",
        "id_namespace": "unmute",
    },
    "jenny": {
        "tier": TIER_A,
        "license": "Jenny TTS custom (commercial OK; UI must be named Jenny / Jenny (Dioco))",
        "license_url": "https://github.com/dioco-group/jenny-tts-dataset",
        "attribution": "Jenny (Dioco)",
        "required_name": "Jenny",
        "id_namespace": "jenny",
    },
    "alba-mackenna": {
        "tier": TIER_A,
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Alba MacKenna (https://huggingface.co/kyutai/tts-voices alba-mackenna/)",
        "id_namespace": "alba-mackenna",
    },
    "thorsten": {
        "tier": TIER_A,
        "license": "CC0 1.0",
        "license_url": "https://www.thorsten-voice.de/en/about/",
        "attribution": "Thorsten Müller / Thorsten-Voice",
        "required_name": "Thorsten",
        "id_namespace": "thorsten",
    },
    # Tier B/C are registered so the script can refuse them by name.
    "librivox": {"tier": TIER_B, "id_namespace": "librivox"},
    "libritts-r": {"tier": TIER_B, "id_namespace": "libritts-r"},
    "vctk": {"tier": TIER_B, "id_namespace": "vctk"},
    "hifi-tts": {"tier": TIER_B, "id_namespace": "hifi-tts"},
    "cml-tts": {"tier": TIER_B, "id_namespace": "cml-tts"},
    "voice-zero": {"tier": TIER_B, "id_namespace": "voice-zero"},
    "common-voice": {"tier": TIER_C, "id_namespace": "common-voice"},
    "globe": {"tier": TIER_C, "id_namespace": "globe"},
    "ears": {"tier": TIER_C, "id_namespace": "ears"},
    "expresso": {"tier": TIER_C, "id_namespace": "expresso"},
    "emilia": {"tier": TIER_C, "id_namespace": "emilia"},
    "voxceleb": {"tier": TIER_C, "id_namespace": "voxceleb"},
}

UNMUTE_BLOB = "https://huggingface.co/kyutai/tts-voices/blob/main/voice-donations/{name}"
HEX_ID_RE = re.compile(r"(?:unmute:|voice-donations/)([0-9a-f]{4,})(?:_enhanced)?(?:\.wav)?", re.I)
UNMUTE_HEX_ONLY_RE = re.compile(r"^[0-9a-f]{4,}$")
# Opaque ids for donations whose official filename is not a hex id (often a
# donor-chosen name). Formula is public so the voice-library aggregator can
# match without publishing those filenames: sha256("unmute-stem:" + stem)[:12]
UNMUTE_STEM_SALT = "unmute-stem:"


def is_unmute_hex_id(stem: str | None) -> bool:
    return bool(stem and UNMUTE_HEX_ONLY_RE.fullmatch(stem))


def opaque_unmute_id(stem: str) -> str:
    if is_unmute_hex_id(stem):
        return stem.lower()
    return hashlib.sha256((UNMUTE_STEM_SALT + stem).encode("utf-8")).hexdigest()[:12]


def fingerprint_url(url: str) -> str:
    return "urlsha256:" + hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()


def unmute_url_fingerprints(stem: str) -> list[str]:
    """Stable, non-identifying fingerprints of official HF donation URLs."""
    fps: list[str] = []
    for name in (f"{stem}.wav", f"{stem}_enhanced.wav"):
        url = UNMUTE_BLOB.format(name=name)
        fps.append(fingerprint_url(url))
    return sorted(set(fps))


def public_unmute_source_url(stem: str, wav_name: str) -> str:
    # Only hex stems are safe to publish; other official names can identify donors.
    if is_unmute_hex_id(stem):
        return UNMUTE_BLOB.format(name=wav_name)
    return ""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SourceNotAllowed(ValueError):
    pass


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def library_catalog_ready(root: Path) -> bool:
    return (root / "catalog.json").is_file()


def resolve_default_source(library_root: Path | None = None) -> str:
    root = library_root if library_root is not None else VOICE_LIBRARY_ROOT
    if library_catalog_ready(root):
        return "voice-library"
    return "unmute-donations"


def used_ids(used: dict) -> set[str]:
    return {row["speaker_id"] for row in used.get("speakers", []) if row.get("speaker_id")}


def used_library_names(used: dict) -> set[str]:
    return {row["library_name"] for row in used.get("speakers", []) if row.get("library_name")}


def denylist_ids(deny: dict) -> set[str]:
    ids = {str(x) for x in deny.get("ids", [])}
    for url in deny.get("source_urls", []) or []:
        ids.add(str(url))
        hid = unmute_hex_from_text(url)
        if hid:
            ids.add(f"unmute:{hid}")
    return ids


def normalize_url(url: str) -> str:
    url = (url or "").strip()
    # Treat blob/resolve/raw of the same path as one identity.
    url = url.replace("/resolve/main/", "/blob/main/").replace("/raw/main/", "/blob/main/")
    return url.rstrip("/")


def unmute_hex_from_text(value: str | None) -> str | None:
    if not value:
        return None
    m = HEX_ID_RE.search(value)
    return m.group(1).lower() if m else None


def identity_keys(row: dict) -> set[str]:
    """Keys used to prevent re-importing the same upstream recording."""
    keys: set[str] = set()
    for field in ("speaker_id", "upstream_id", "source_url"):
        val = row.get(field)
        if val:
            keys.add(str(val))
            if field == "source_url":
                keys.add("url:" + normalize_url(str(val)))
                keys.add(fingerprint_url(str(val)))
        hid = unmute_hex_from_text(str(val) if val else "")
        if hid:
            keys.add(f"unmute:{hid}")
    sha = row.get("content_sha256")
    if sha:
        keys.add(str(sha))
        keys.add(f"sha256:{sha}")
    for fp in row.get("url_fingerprints") or []:
        if fp:
            keys.add(str(fp))
    # In-memory only: official donation stem, including donor-chosen names.
    # Never persist this field to the repo.
    stem = row.get("_origin_stem") or row.get("origin_stem")
    if stem:
        keys.add(str(stem))
        keys.add(f"unmute:{opaque_unmute_id(str(stem))}")
        keys.update(unmute_url_fingerprints(str(stem)))
    return keys


def used_identity_keys(used: dict) -> set[str]:
    keys: set[str] = set()
    for row in used.get("speakers", []):
        keys |= identity_keys(row)
    return keys


def already_imported(row: dict, used: dict, extra_denied: set[str] | None = None) -> bool:
    seen = used_identity_keys(used)
    if extra_denied:
        seen |= extra_denied
    return bool(identity_keys(row) & seen)


def assert_source_allowed(source: str, allow_tier_b: bool = False) -> dict:
    if source not in SOURCES:
        raise SourceNotAllowed(
            f"Unknown source {source!r}. Known: {', '.join(sorted(SOURCES))}"
        )
    meta = SOURCES[source]
    tier = meta["tier"]
    if tier == TIER_C:
        raise SourceNotAllowed(
            f"Source {source!r} is excluded (tier C): non-commercial, "
            "unclear consent, re-hosting restrictions, or public-figure audio."
        )
    if tier == TIER_B and not allow_tier_b:
        raise SourceNotAllowed(
            f"Source {source!r} is tier B (commercial training may be OK, but "
            "speakers did not consent to one-to-one voice cloning). "
            "Pass --allow-tier-b only for research, not for library voices."
        )
    return meta


def speaker_id_for(source: str, raw_id: str) -> str:
    ns = SOURCES[source]["id_namespace"]
    return f"{ns}:{raw_id}"


def pick_library_name(taken: set[str], required: str | None = None) -> str:
    if required:
        if required in taken:
            raise ValueError(f"Required name {required!r} is already in the library")
        return required
    for name in NAME_POOL:
        if name not in taken:
            return name
    raise ValueError("Name pool is exhausted; add more fictional names")


def pick_color(taken: set[str]) -> str:
    for color in COLOR_POOL:
        if color not in taken:
            return color
    return "#5A6B7C"


def load_app_colors(app_py: Path = APP_PY) -> set[str]:
    if not app_py.exists():
        return set()
    return set(re.findall(r'"color":\s*"(#[0-9A-Fa-f]{6})"', app_py.read_text(encoding="utf-8")))


def _mean_abs_pcm16(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    n = len(pcm) // 2
    total = 0
    for i in range(n):
        total += abs(struct.unpack_from("<h", pcm, i * 2)[0])
    return total / n


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def wav_diversity_features(path: Path) -> dict:
    """Cheap features so we can avoid picking near-duplicates when metadata is missing."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2 or ch != 1 or not frames:
        return {"duration": 0.0, "energy": 0.0, "zero_cross_rate": 0.0}
    n = len(frames) // 2
    energy = _mean_abs_pcm16(frames)
    zc = 0
    prev = struct.unpack_from("<h", frames, 0)[0]
    step = max(1, n // 4000)
    for i in range(step, n, step):
        sample = struct.unpack_from("<h", frames, i * 2)[0]
        if (sample >= 0) != (prev >= 0):
            zc += 1
        prev = sample
    zcr = zc / max(1, n / step)
    return {
        "duration": n / float(sr),
        "energy": energy,
        "zero_cross_rate": zcr,
    }


def feature_distance(a: dict, b: dict) -> float:
    de = (a.get("energy", 0) - b.get("energy", 0)) / 4000.0
    dz = (a.get("zero_cross_rate", 0) - b.get("zero_cross_rate", 0)) * 8.0
    dd = (a.get("duration", 0) - b.get("duration", 0)) / 10.0
    return (de * de + dz * dz + dd * dd) ** 0.5


def trait_bucket(row: dict) -> tuple:
    return (
        row.get("gender") or row.get("gender_presentation") or "unknown",
        (row.get("accent") or "unspecified").lower(),
        row.get("age_band") or row.get("age_range") or "adult",
        row.get("timbre") or "unspecified",
        row.get("pace") or "unspecified",
    )


def pick_diverse(candidates: list[dict], count: int, existing_features: list[dict] | None = None) -> list[dict]:
    """Greedy coverage of (gender, accent, age, timbre, pace), then feature distance."""
    if count <= 0 or not candidates:
        return []
    if count >= len(candidates):
        return list(candidates)

    selected: list[dict] = []
    remaining = list(candidates)

    def coverage_gain(item: dict) -> float:
        before = {trait_bucket(s) for s in selected}
        after = set(before)
        after.add(trait_bucket(item))
        # Prefer filling a missing gender early.
        genders = { (s.get("gender") or "unknown") for s in selected }
        gender = item.get("gender") or "unknown"
        gender_bonus = 2.0 if gender in {"M", "F"} and gender not in genders and genders else 0.0
        # Audio distance from already selected (and existing library, if given).
        feat = item.get("features") or {}
        anchors = list(existing_features or []) + [s.get("features") or {} for s in selected]
        dist = min((feature_distance(feat, p) for p in anchors), default=0.0) if feat else 0.0
        return (len(after) - len(before)) * 10.0 + gender_bonus + dist

    # Seed: if both genders exist, start with one of each eventually via the bonus.
    remaining.sort(key=lambda c: (c.get("speaker_id") or ""))
    while remaining and len(selected) < count:
        remaining.sort(key=lambda c: (-coverage_gain(c), c.get("speaker_id") or ""))
        selected.append(remaining.pop(0))
    return selected


def list_unmute_from_cache(cache_dir: Path) -> list[dict]:
    """Local snapshot of kyutai/tts-voices voice-donations/*.wav.

    Prefers *_enhanced.wav when present (ai-coustics cleaned). Falls back to
    the original if the enhanced file is missing or clearly worse on SNR.
    """
    # Import here to keep --help fast and tests free of optional deps when unused.
    from voice_analyze import quality_metrics, read_wav_mono_16

    cache_dir = Path(cache_dir)
    originals: dict[str, Path] = {}
    enhanced: dict[str, Path] = {}
    for path in sorted(cache_dir.glob("*.wav")):
        if path.name.endswith("_enhanced.wav"):
            raw_id = path.name[: -len("_enhanced.wav")]
            enhanced[raw_id] = path
        else:
            raw_id = path.stem
            originals[raw_id] = path
    ids = sorted(set(originals) | set(enhanced))
    out = []
    for origin_stem in ids:
        public_id = opaque_unmute_id(origin_stem)
        chosen = enhanced.get(origin_stem) or originals.get(origin_stem)
        variant = "enhanced" if origin_stem in enhanced and chosen == enhanced[origin_stem] else "original"
        if origin_stem in enhanced and origin_stem in originals:
            try:
                sr_e, s_e = read_wav_mono_16(enhanced[origin_stem])
                sr_o, s_o = read_wav_mono_16(originals[origin_stem])
                qe, qo = quality_metrics(s_e, sr_e), quality_metrics(s_o, sr_o)
                # Prefer enhanced unless it is clearly worse (or only the original is "ok").
                if qe["ok"] is False and qo["ok"]:
                    chosen, variant = originals[origin_stem], "original"
                elif qe["snr_db"] + 1.5 < qo["snr_db"] and qo["ok"]:
                    chosen, variant = originals[origin_stem], "original"
            except Exception:
                pass
        wav_name = chosen.name
        identity_path = originals.get(origin_stem) or chosen
        try:
            content_sha = file_sha256(identity_path)
        except OSError:
            content_sha = ""
        item = {
            "source": "unmute-donations",
            "raw_id": public_id,
            "speaker_id": speaker_id_for("unmute-donations", public_id),
            "path": chosen,
            "variant": variant,
            "license": SOURCES["unmute-donations"]["license"],
            "attribution": SOURCES["unmute-donations"]["attribution"],
            "source_url": public_unmute_source_url(origin_stem, wav_name),
            "upstream_id": speaker_id_for("unmute-donations", public_id),
            "content_sha256": content_sha,
            "url_fingerprints": unmute_url_fingerprints(origin_stem),
            # In-memory only; stripped before any repo write.
            "_origin_stem": origin_stem,
        }
        try:
            item["duration"] = wav_duration_seconds(chosen)
            item["features"] = wav_diversity_features(chosen)
        except wave.Error:
            item["duration"] = 0.0
        out.append(item)
    return out


def _iter_library_ids(catalog: dict | list, root: Path) -> list[str]:
    # The aggregator catalog.json is a top-level list of voice objects.
    if isinstance(catalog, list):
        voices = catalog
    else:
        voices = catalog.get("voices", catalog.get("ids"))
    if voices is None:
        voices_dir = root / "voices"
        if not voices_dir.is_dir():
            return []
        ids = []
        for d in sorted(voices_dir.iterdir()):
            if d.is_dir() and (d / "meta.json").exists() and (d / "reference.wav").exists():
                ids.append(d.name)
        return ids
    out = []
    for item in voices:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and item.get("id"):
            out.append(str(item["id"]))
    return out


def load_library_denylist(root: Path) -> set[str]:
    data = load_json(root / "denylist.json", {"ids": []})
    if isinstance(data, list):
        data = {"ids": data}
    ids = denylist_ids(data)
    for key in ("withdrawn_ids", "withdrawn_source_refs"):
        for item in data.get(key, []) or []:
            ids.add(str(item))
    return ids


def list_voice_library(root: Path) -> list[dict]:
    """Read the aggregator catalog. Only status=cleared and usage=one_to_one."""
    root = Path(root)
    catalog = load_json(root / "catalog.json", {})
    lib_deny = load_library_denylist(root)
    catalog_by_id: dict[str, dict] = {}
    catalog_items = catalog if isinstance(catalog, list) else (
        catalog.get("voices", catalog.get("ids")) if isinstance(catalog, dict) else None
    )
    if isinstance(catalog_items, list):
        for item in catalog_items:
            if isinstance(item, dict) and item.get("id"):
                catalog_by_id[str(item["id"])] = item
    rows = []
    for raw_id in _iter_library_ids(catalog, root):
        voice_dir = root / "voices" / raw_id
        meta_path = voice_dir / "meta.json"
        wav_path = voice_dir / "reference.wav"
        if not meta_path.exists() or not wav_path.exists():
            continue
        meta = load_json(meta_path, {})
        cat = catalog_by_id.get(raw_id) or {}
        status = (meta.get("status") or cat.get("status") or "").lower()
        usage = (meta.get("usage") or cat.get("usage") or "").lower()
        if status != "cleared" or usage != "one_to_one":
            continue
        # If the catalog itself marks the entry, both sides must agree.
        if cat:
            cat_status = (cat.get("status") or status).lower()
            cat_usage = (cat.get("usage") or usage).lower()
            if cat_status != "cleared" or cat_usage != "one_to_one":
                continue
        traits = meta.get("traits") or {}
        gender_raw = str(traits.get("gender_presentation") or traits.get("gender") or "unknown").strip().lower()
        gender = {"m": "M", "masculine": "M", "male": "M", "f": "F", "feminine": "F", "female": "F"}.get(gender_raw, "unknown")
        row = {
            "source": "voice-library",
            "raw_id": raw_id,
            "speaker_id": speaker_id_for("voice-library", raw_id),
            "path": wav_path,
            "license": meta.get("license") or "",
            "attribution": meta.get("attribution") or cat.get("attribution") or _default_library_attribution(raw_id, meta),
            "source_url": meta.get("source_url") or "",
            "upstream_id": meta.get("upstream_id") or "",
            "gender": gender,
            "gender_presentation": gender,
            "accent": traits.get("accent") or "unspecified",
            "age_band": traits.get("age_range") or traits.get("age_band") or "adult",
            "age_range": traits.get("age_range") or traits.get("age_band") or "adult",
            "timbre": _first(traits.get("timbre")) or "unspecified",
            "pace": traits.get("pace") or "unspecified",
            "energy": traits.get("energy") or "unspecified",
            "style_tags": list(traits.get("style_tags") or []),
            "language": traits.get("language") or cat.get("language") or "",
            "required_name": meta.get("required_name") or REQUIRED_LIBRARY_NAMES.get(raw_id),
            "content_sha256": meta.get("content_sha256") or cat.get("content_sha256") or "",
            "display_name": meta.get("display_name") or cat.get("display_name") or "",
            "library_denylist_hit": False,
        }
        if already_imported(row, {"speakers": []}, extra_denied=lib_deny) or (
            row["speaker_id"] in lib_deny
            or raw_id in lib_deny
            or (row.get("source_url") and normalize_url(row["source_url"]) in {normalize_url(x) for x in lib_deny})
            or (unmute_hex_from_text(row.get("source_url") or "") and f"unmute:{unmute_hex_from_text(row.get('source_url'))}" in lib_deny)
        ):
            continue
        try:
            row["duration"] = wav_duration_seconds(wav_path)
            row["features"] = wav_diversity_features(wav_path)
        except wave.Error:
            row["duration"] = 0.0
        rows.append(row)
    return rows


def _first(value) -> str | None:
    if not value:
        return None
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else None
    return str(value)


def tags_from_traits(row: dict) -> list[str]:
    """Map aggregator / analyzer traits into short VOICE_INFO tags."""
    tags: list[str] = []
    for item in row.get("style_tags") or []:
        if item and str(item) not in tags:
            tags.append(str(item))
    accent = (row.get("accent") or "").strip()
    if accent and accent.lower() not in {"unspecified", "unknown", "other", ""}:
        pretty = accent.replace("_", " ").replace("-", " ").title()
        aliases = {
            "Us": "American",
            "Usa": "American",
            "America": "American",
            "England": "British",
            "Uk": "British",
            "Wales": "Welsh",
            "Scotland": "Scottish",
            "Ireland": "Irish",
            "Australia": "Australian",
            "Canada": "Canadian",
            "India": "Indian",
            "Indian": "Indian",
            "Newzealand": "New Zealand",
            "New Zealand": "New Zealand",
            "Hongkong": "Hong Kong",
            "Hong Kong": "Hong Kong",
            "Philippines": "Filipino",
            "Southatlandtic": "South Atlantic",
            "South Atlantic": "South Atlantic",
            "Bermuda": "Bermudian",
            "Malaysia": "Malaysian",
            "African": "African",
        }
        pretty = aliases.get(pretty, pretty)
        if pretty not in tags:
            tags.append(pretty)
    timbre = (row.get("timbre") or "").strip()
    if timbre and timbre.lower() not in {"unspecified", "unknown"}:
        t = timbre.title()
        if t not in tags:
            tags.append(t)
    pace = (row.get("pace") or "").strip()
    if pace and pace.lower() not in {"unspecified", "moderate", "unknown"}:
        p = pace.title()
        if p not in tags:
            tags.append(p)
    age = (row.get("age_band") or row.get("age_range") or "").strip()
    if age in {"youth", "young", "youthful"}:
        if "Youthful" not in tags:
            tags.append("Youthful")
    elif age in {"older", "senior"}:
        if "Older" not in tags:
            tags.append("Older")
    return tags[:3] or ["Conversational"]


def filter_available(
    rows: Iterable[dict],
    used: dict | set,
    denied: set[str],
    min_seconds: float,
) -> list[dict]:
    if isinstance(used, dict):
        used_set = used_identity_keys(used)
        used_dict = used
    else:
        used_set = set(used)
        used_dict = {"speakers": [{"speaker_id": x} for x in used_set]}
    available = []
    for row in rows:
        if already_imported(row, used_dict, extra_denied=denied):
            continue
        if row.get("speaker_id") in denied or row.get("raw_id") in denied:
            continue
        dur = float(row.get("duration") or 0.0)
        if dur and dur < min_seconds:
            continue
        available.append(row)
    return available


def _ensure_quality_scores(traits: dict, src: Path, *, use_dnsmos: bool) -> bool:
    """Fill DNSMOS / bandwidth / LUFS on a cached row. True if the cache entry changed."""
    from voice_analyze import (
        detect_dnsmos,
        effective_bandwidth_hz,
        measure_source_lufs,
        PUMP_BAK_MIN,
        read_wav_mono_16,
    )
    from voice_loudness import would_pump

    need_bw = "bandwidth_hz" not in traits
    need_lufs = "source_lufs" not in traits
    need_mos = use_dnsmos and "dnsmos" not in traits
    if not (need_bw or need_lufs or need_mos):
        if "would_pump" not in traits and traits.get("source_lufs") is not None:
            bak = (traits.get("dnsmos") or {}).get("bak_mos")
            snr = (traits.get("quality") or {}).get("snr_db")
            traits["would_pump"] = bool(
                would_pump(float(traits["source_lufs"]), bak_mos=bak, snr_db=snr, bak_min=PUMP_BAK_MIN)
            )
            return True
        return False
    sr, samples = read_wav_mono_16(src)
    if need_bw:
        traits["bandwidth_hz"] = round(effective_bandwidth_hz(samples, sr), 1)
    if need_lufs:
        lufs = measure_source_lufs(samples, sr)
        if lufs is not None:
            traits["source_lufs"] = lufs
    if need_mos:
        traits["dnsmos"] = detect_dnsmos(src, samples, sr)
    if traits.get("source_lufs") is not None:
        bak = (traits.get("dnsmos") or {}).get("bak_mos")
        snr = (traits.get("quality") or {}).get("snr_db")
        traits["would_pump"] = bool(
            would_pump(float(traits["source_lufs"]), bak_mos=bak, snr_db=snr, bak_min=PUMP_BAK_MIN)
        )
    return True


def attach_analysis(
    rows: list[dict],
    cache_path: Path,
    *,
    english_only: bool = True,
    min_conf: float = LANG_MIN_CONF,
    lang_detector=None,
    use_whisper: bool = True,
    use_accent: bool = True,
    use_dnsmos: bool = True,
) -> tuple[list[dict], dict]:
    """Fill language/traits from cache or analyzer; drop non-English / low quality."""
    from voice_analyze import (
        analyze_clip,
        is_english,
        is_usable,
        load_cache,
        quality_gate_reasons,
        save_cache,
    )

    cache = load_cache(cache_path)
    clips = cache.setdefault("clips", {})
    kept = []
    stats = {
        "analyzed": 0, "cached": 0, "english": 0, "non_english": 0,
        "low_quality": 0, "quality_gate": 0, "total": len(rows),
    }
    for row in rows:
        cache_key = f"{row['source']}:{row['raw_id']}:{row.get('variant') or 'default'}"
        cached = clips.get(cache_key)
        src = Path(row["path"])
        if cached and cached.get("source_mtime") == int(src.stat().st_mtime):
            traits = cached
            if _ensure_quality_scores(traits, src, use_dnsmos=use_dnsmos):
                clips[cache_key] = traits
                stats["analyzed"] += 1
            else:
                stats["cached"] += 1
        else:
            traits = analyze_clip(
                src,
                lang_detector=lang_detector,
                use_whisper=use_whisper and lang_detector is None,
                use_accent=use_accent,
                use_dnsmos=use_dnsmos,
            )
            traits["source_mtime"] = int(src.stat().st_mtime)
            clips[cache_key] = traits
            stats["analyzed"] += 1
        row.update({
            "language": traits.get("language"),
            "language_confidence": traits.get("language_confidence"),
            "gender": traits.get("gender") or row.get("gender") or "unknown",
            "gender_confidence": traits.get("gender_confidence"),
            "accent": traits.get("accent") or row.get("accent") or "unspecified",
            "age_band": traits.get("age_band") or row.get("age_band") or "adult",
            "timbre": traits.get("timbre") or row.get("timbre") or "unspecified",
            "pace": traits.get("pace") or row.get("pace") or "unspecified",
            "energy": traits.get("energy") or row.get("energy") or "unspecified",
            "quality": traits.get("quality"),
            "dnsmos": traits.get("dnsmos"),
            "bandwidth_hz": traits.get("bandwidth_hz"),
            "source_lufs": traits.get("source_lufs"),
            "would_pump": traits.get("would_pump"),
        })
        english_ok = (not english_only) or is_english(traits, min_conf)
        gate = quality_gate_reasons(traits, require_dnsmos=use_dnsmos)
        if not english_ok:
            stats["non_english"] += 1
            continue
        if gate:
            stats["low_quality"] += 1
            stats["quality_gate"] += 1
            continue
        if english_only:
            stats["english"] += 1
        kept.append(row)
    save_cache(cache_path, cache)
    return kept, stats


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)


def prepare_reference_and_preview(
    src: Path,
    dest_wav: Path,
    dest_m4a: Path,
    min_seconds: float = MIN_SECONDS,
    max_seconds: float = MAX_SECONDS,
) -> dict:
    """Resample to 24 kHz mono s16, trim leading/trailing silence, cap at max_seconds,
    then two-pass ffmpeg loudnorm to -20 LUFS / -2.0 dBTP.

    Short consented clips (Unmute donations are ~10 s) are kept as-is; they are
    not padded to 60 s. Previews are encoded after normalization.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to prepare voice files")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    dest_m4a.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_wav.with_suffix(".tmp.wav")
    # stop_periods=-1 trims trailing silence from the end. A positive stop
    # period count would treat the first mid-clip pause as the end and drop
    # the rest of the utterance.
    af = (
        "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-40dB:"
        "stop_periods=-1:stop_silence=0.15:stop_threshold=-40dB"
    )

    def _render(use_trim: bool) -> None:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-ac", "1", "-ar", str(TARGET_SR),
            "-t", str(max_seconds),
        ]
        if use_trim:
            cmd += ["-af", af]
        cmd += ["-c:a", "pcm_s16le", str(tmp)]
        run_ffmpeg(cmd)

    _render(use_trim=True)
    dur = wav_duration_seconds(tmp)
    if dur < min_seconds:
        # Fall back to a resample-only render if trim was overly aggressive.
        _render(use_trim=False)
        dur = wav_duration_seconds(tmp)
    if dur < min_seconds:
        tmp.unlink(missing_ok=True)
        label = dest_wav.stem or "clip"
        raise ValueError(f"{label} is only {dur:.2f}s after trim (min {min_seconds}s)")
    # Normalize the trimmed PCM, then encode the preview from the normalized WAV
    # so AAC does not introduce clipping on an already-hot file.
    from voice_loudness import (
        SPEC_TRUE_PEAK_DBTP,
        loudnorm_two_pass,
        measure_loudness,
    )
    try:
        loud = loudnorm_two_pass(tmp, dest_wav, sample_rate=TARGET_SR)
    finally:
        tmp.unlink(missing_ok=True)
    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(dest_wav),
        "-ac", "1", "-ar", str(TARGET_SR),
        "-c:a", "aac", "-b:a", PREVIEW_BITRATE,
        str(dest_m4a),
    ])
    preview = measure_loudness(dest_m4a)
    if preview.get("true_peak_dbtp") is not None and preview["true_peak_dbtp"] > SPEC_TRUE_PEAK_DBTP:
        pad = (preview["true_peak_dbtp"] - SPEC_TRUE_PEAK_DBTP) + 0.3
        run_ffmpeg([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(dest_wav),
            "-ac", "1", "-ar", str(TARGET_SR),
            "-af", f"volume=-{pad:.2f}dB",
            "-c:a", "aac", "-b:a", PREVIEW_BITRATE,
            str(dest_m4a),
        ])
        preview = measure_loudness(dest_m4a)
    return {
        "duration": wav_duration_seconds(dest_wav),
        "wav": dest_wav,
        "preview": dest_m4a,
        "loudness": loud,
        "preview_loudness": preview,
    }



def gate_library_candidates(
    rows: list[dict],
    *,
    english_only: bool = True,
    use_dnsmos: bool = True,
) -> tuple[list[dict], dict]:
    """Apply the strict quality gate to vetted library clips.

    Does not change thresholds. Language is the catalog language code.
    """
    from voice_analyze import analyze_clip, quality_gate_reasons

    kept = []
    stats = {
        "english": 0,
        "non_english": 0,
        "low_quality": 0,
        "quality_gate": 0,
        "rejected": [],
    }
    for row in rows:
        lang = (row.get("language") or "").strip().lower()
        traits = analyze_clip(
            Path(row["path"]),
            use_whisper=False,
            use_accent=False,
            use_dnsmos=use_dnsmos,
        )
        reasons = quality_gate_reasons(
            traits,
            require_dnsmos=use_dnsmos,
            strict=use_dnsmos,
        )
        metrics = {
            "id": row.get("raw_id"),
            "language": lang,
            "reasons": reasons,
            "bandwidth_hz": traits.get("bandwidth_hz"),
            "source_lufs": traits.get("source_lufs"),
            "would_pump": traits.get("would_pump"),
            "dnsmos": traits.get("dnsmos"),
            "quality": traits.get("quality"),
        }
        if reasons:
            stats["quality_gate"] += 1
            stats["low_quality"] += 1
            stats["rejected"].append(metrics)
            print(
                f"skip {row.get('raw_id')}: quality gate {','.join(reasons)} "
                f"metrics={json.dumps(metrics, sort_keys=True)}",
                file=sys.stderr,
            )
            continue
        if english_only and lang not in {"en", "english"}:
            stats["non_english"] += 1
            print(f"skip {row.get('raw_id')}: language {lang or 'unknown'} (English-only default)", file=sys.stderr)
            continue
        if lang in {"en", "english"}:
            stats["english"] += 1
        else:
            stats["non_english"] += 1
        row["quality_metrics"] = metrics
        kept.append(row)
    return kept, stats


def pick_diverse_preferring(
    candidates: list[dict],
    count: int,
    preferred_ids: list[str] | None = None,
) -> list[dict]:
    """Keep preferred speaker_ids that still pass, then fill with pick_diverse."""
    preferred_ids = list(preferred_ids or [])
    by_id = {c["speaker_id"]: c for c in candidates}
    selected = [by_id[i] for i in preferred_ids if i in by_id]
    selected_ids = {s["speaker_id"] for s in selected}
    remaining = [c for c in candidates if c["speaker_id"] not in selected_ids]
    need = max(0, count - len(selected))
    if need:
        anchors = [s.get("features") or {} for s in selected]
        selected.extend(pick_diverse(remaining, need, existing_features=anchors))
    return selected


def drop_library_names(names: set[str], used: dict) -> dict:
    """Remove catalog entries and audio for the given library names. Does not push."""
    names = {str(n) for n in names}
    used["speakers"] = [s for s in used.get("speakers", []) if s.get("library_name") not in names]
    save_json(USED_PATH, used)
    for name in names:
        for path in (REF_DIR / f"{name}.wav", PREVIEW_DIR / f"{name}.m4a", MODAL_VOICES / f"{name}.wav"):
            path.unlink(missing_ok=True)
    if ATTRIB_PATH.exists():
        lines = []
        for line in ATTRIB_PATH.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.startswith("| ") and not line.startswith("| Library") and not line.startswith("| ---"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if cells and cells[0] in names:
                    continue
            lines.append(line)
        ATTRIB_PATH.write_text("".join(lines), encoding="utf-8")
    if APP_PY.exists() and names:
        text_app = APP_PY.read_text(encoding="utf-8")
        start = text_app.find("VOICE_INFO = {")
        end = text_app.find("\nVOICE_GENDERS", start)
        if start >= 0 and end >= 0:
            block = text_app[start:end]
            close = block.rfind("}")
            body = block[:close]
            kept_lines = []
            skip = False
            for line in body.splitlines():
                m = re.match(r'\s*"([^"]+)":\s*\{', line)
                if m and m.group(1) in names:
                    skip = True
                if skip:
                    if line.rstrip().endswith("},") or line.rstrip().endswith("}"):
                        skip = False
                    continue
                kept_lines.append(line)
            new_body = "\n".join(kept_lines).rstrip()
            if not new_body.endswith(","):
                new_body += ","
            APP_PY.write_text(text_app[:start] + new_body + "\n}" + text_app[end:], encoding="utf-8")
    return used



def append_voices_md(path: Path, rows: list[dict]) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = []
    if "*(none added in this change)*" in existing:
        existing = existing.replace(
            "| *(none added in this change)* | | | | | |\n",
            "",
        )
    if existing and not existing.endswith("\n"):
        existing += "\n"
    for row in rows:
        lines.append(
            "| {library_name} | {source} | `{speaker_id}` | {license} | {consent_tier} | {attribution} |\n".format(**row)
        )
    marker = "| --- | --- | --- | --- | --- | --- |\n"
    if marker in existing:
        head, tail = existing.split(marker, 1)
        path.write_text(head + marker + "".join(lines) + tail, encoding="utf-8")
    else:
        path.write_text(existing + "".join(lines), encoding="utf-8")


def upsert_voice_info(app_py: Path, entries: list[dict]) -> None:
    """Insert or replace VOICE_INFO entries before the closing brace of the dict."""
    text = app_py.read_text(encoding="utf-8")
    start = text.find("VOICE_INFO = {")
    if start < 0:
        raise RuntimeError("VOICE_INFO dict not found in app.py")
    # Find the matching close at beginning of a line before VOICE_GENDERS.
    end_marker = "\nVOICE_GENDERS"
    end = text.find(end_marker, start)
    if end < 0:
        raise RuntimeError("VOICE_GENDERS marker not found after VOICE_INFO")
    block = text[start:end]
    # Ensure the dict ends with }\n
    close = block.rfind("}")
    if close < 0:
        raise RuntimeError("Could not find end of VOICE_INFO")
    body = block[:close].rstrip()
    # Drop any previous generated entries we are replacing (same names).
    names = {e["library_name"] for e in entries}
    kept_lines = []
    skip = False
    for line in body.splitlines():
        m = re.match(r'\s*"([^"]+)":\s*\{', line)
        if m and m.group(1) in names:
            skip = True
        if skip:
            if line.rstrip().endswith("},") or line.rstrip().endswith("}"):
                skip = False
            continue
        kept_lines.append(line)
    body = "\n".join(kept_lines).rstrip()
    if not body.endswith(","):
        # last entry should have a trailing comma before we append
        # (the last existing entry already has a comma in this file)
        pass
    if not body.endswith(","):
        body += ","
    new_lines = [
        "",
        "    # Consented Unmute Voice Donation / vetted library presets.",
        "    # CC0 or per-voice license; donors agreed to public TTS use.",
    ]
    for e in entries:
        tags = ", ".join(json.dumps(t) for t in e["tags"])
        new_lines.append(
            f'    "{e["library_name"]}": {{"gender": "{e["gender"]}", "tags": [{tags}], "color": "{e["color"]}"}},'
        )
    new_block = body + "\n" + "\n".join(new_lines) + "\n}"
    app_py.write_text(text[:start] + new_block + text[end:], encoding="utf-8")


def apply_batch(
    picks: list[dict],
    used: dict,
    source_meta: dict,
    names_taken: set[str],
    *,
    update_app: bool = True,
) -> list[dict]:
    applied = []
    colors_taken = load_app_colors()
    for row in picks:
        required = row.get("required_name") or (
            source_meta.get("required_name") if len(picks) == 1 else None
        )
        name = pick_library_name(names_taken, required)
        names_taken.add(name)
        color = pick_color(colors_taken)
        colors_taken.add(color)
        src = Path(row["path"])
        dest_wav = REF_DIR / f"{name}.wav"
        dest_m4a = PREVIEW_DIR / f"{name}.m4a"
        prepared = prepare_reference_and_preview(src, dest_wav, dest_m4a)
        # Also stage a copy for the existing Modal mount (gitignored).
        try:
            MODAL_VOICES.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest_wav, MODAL_VOICES / f"{name}.wav")
        except OSError:
            pass
        gender = row.get("gender") if row.get("gender") in {"M", "F"} else "M"
        tags = tags_from_traits(row)
        attribution = row.get("attribution") or source_meta.get("attribution") or ""
        record = {
            "library_name": name,
            "source": row["source"],
            "speaker_id": row["speaker_id"],
            "upstream_id": row.get("upstream_id") or row["speaker_id"],
            "source_url": row.get("source_url") or "",
            "content_sha256": row.get("content_sha256") or "",
            "url_fingerprints": list(row.get("url_fingerprints") or []),
            "consent_tier": TIER_A,
            "license": row.get("license") or source_meta.get("license", ""),
            "attribution": attribution,
            "status": "prepared",
            "gender": gender,
            "tags": tags,
            "color": color,
            "duration_seconds": round(prepared["duration"], 2),
            "reference": str(dest_wav.relative_to(ROOT)),
            "preview": str(dest_m4a.relative_to(ROOT)),
            "variant": row.get("variant") or "",
            "accent": row.get("accent") or "",
            "age_band": row.get("age_band") or "",
            "timbre": row.get("timbre") or "",
            "pace": row.get("pace") or "",
        }
        used.setdefault("speakers", []).append(
            {
                k: record[k]
                for k in (
                    "library_name", "source", "speaker_id", "upstream_id",
                    "source_url", "content_sha256", "url_fingerprints",
                    "consent_tier", "license", "status",
                )
            }
        )
        applied.append(record)
    save_json(USED_PATH, used)
    append_voices_md(ATTRIB_PATH, applied)
    if update_app and applied:
        upsert_voice_info(APP_PY, applied)
    return applied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=8, help="Voices to add this run (5–10 recommended)")
    p.add_argument(
        "--source",
        default=None,
        help="Source key (default: voice-library if catalog.json exists, else unmute-donations)",
    )
    p.add_argument("--cache-dir", type=Path, help="Local snapshot of unmute voice-donations/*.wav")
    p.add_argument("--library-root", type=Path, default=VOICE_LIBRARY_ROOT)
    p.add_argument("--min-seconds", type=float, default=MIN_SECONDS)
    p.add_argument("--allow-tier-b", action="store_true", help="Do not use for library voices")
    p.add_argument("--apply", action="store_true", help="Write wav/m4a, used_speakers.json, VOICES.md, VOICE_INFO")
    p.add_argument("--list-sources", action="store_true")
    p.add_argument("--english-only", dest="english_only", action="store_true", default=True)
    p.add_argument("--all-languages", dest="english_only", action="store_false")
    p.add_argument("--lang-min-conf", type=float, default=LANG_MIN_CONF)
    p.add_argument("--no-whisper", action="store_true", help="Skip faster-whisper (use cached or injected language only)")
    p.add_argument("--no-accent", action="store_true", help="Skip optional SpeechBrain accent-id")
    p.add_argument("--no-dnsmos", action="store_true", help="Skip Microsoft DNSMOS P.835 (tests / offline)")
    p.add_argument(
        "--prefer-ids",
        default="",
        help="Comma-separated speaker_ids to keep if they still pass the quality gate",
    )
    p.add_argument(
        "--drop-names",
        default="",
        help="Comma-separated library names to remove before applying a replacement batch",
    )
    p.add_argument("--analysis-cache", type=Path, default=CACHE_PATH)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Allow tests / CLI to import voice_analyze from the same directory.
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    args = parse_args(argv)
    if args.list_sources:
        for name, meta in SOURCES.items():
            print(f"{name}\ttier={meta['tier']}\t{meta.get('license', '')}")
        return 0

    source = args.source or resolve_default_source(args.library_root)
    if args.source is None and source == "unmute-donations":
        print("voice-library catalog not ready; falling back to unmute-donations", file=sys.stderr)

    try:
        source_meta = assert_source_allowed(source, allow_tier_b=args.allow_tier_b)
    except SourceNotAllowed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.count < 1:
        print("error: --count must be >= 1", file=sys.stderr)
        return 2

    used = load_json(USED_PATH, {"version": 1, "speakers": []})
    deny = load_json(DENY_PATH, {"version": 1, "ids": []})
    denied = denylist_ids(deny)
    prefer_ids = [x.strip() for x in (args.prefer_ids or "").split(",") if x.strip()]
    drop_name_set = {x.strip() for x in (args.drop_names or "").split(",") if x.strip()}
    # When replacing or re-normalizing a batch, those ids must stay in the
    # candidate pool even though they are already in used_speakers.json.
    used_for_filter = used
    if prefer_ids or drop_name_set:
        used_for_filter = {
            "speakers": [
                s for s in used.get("speakers", [])
                if s.get("library_name") not in drop_name_set
                and s.get("speaker_id") not in set(prefer_ids)
            ]
        }

    if source == "voice-library":
        rows = list_voice_library(args.library_root)
        # Library voices are pre-vetted; still honor our used/denylist and duration.
        available = filter_available(rows, used_for_filter, denied, args.min_seconds)
        # Same strict audio gate as unmute-donations. Language comes from the
        # vetted catalog metadata, not Whisper. Default stays English-only;
        # --all-languages keeps cleared non-English library voices.
        available, stats = gate_library_candidates(
            available,
            english_only=args.english_only,
            use_dnsmos=not args.no_dnsmos,
        )
        stats["total"] = len(rows)
        stats["from"] = "voice-library"
    elif source == "unmute-donations":
        if not args.cache_dir:
            print(
                "error: pass --cache-dir pointing at a local snapshot of "
                "kyutai/tts-voices voice-donations/ (prefer *_enhanced.wav).",
                file=sys.stderr,
            )
            return 2
        rows = list_unmute_from_cache(args.cache_dir)
        available = filter_available(rows, used_for_filter, denied, args.min_seconds)
        available, stats = attach_analysis(
            available,
            args.analysis_cache,
            english_only=args.english_only,
            min_conf=args.lang_min_conf,
            use_whisper=not args.no_whisper,
            use_accent=not args.no_accent,
            use_dnsmos=not args.no_dnsmos,
        )
    else:
        print(
            f"error: listing for {source!r} is not implemented in this script yet; "
            "use voice-library or unmute-donations. See voices/README.md.",
            file=sys.stderr,
        )
        return 2

    preferred = prefer_ids
    picks = pick_diverse_preferring(available, args.count, preferred)
    print(
        f"source={source} candidates={stats.get('total', len(rows))} "
        f"english={stats.get('english', len(available))} "
        f"available={len(available)} picked={len(picks)}"
        + (f" non_english={stats['non_english']}" if "non_english" in stats else "")
        + (f" low_quality={stats['low_quality']}" if "low_quality" in stats else "")
        + (f" quality_gate={stats['quality_gate']}" if "quality_gate" in stats else "")
    )
    keep_names = {
        s["speaker_id"]: s["library_name"]
        for s in used.get("speakers", [])
        if s.get("speaker_id") and s.get("library_name")
    }
    drop = {x.strip() for x in (args.drop_names or "").split(",") if x.strip()}
    if drop:
        used = drop_library_names(drop, used)
        print(f"dropped library names: {', '.join(sorted(drop))}")
    taken = used_library_names(used)
    preview_names = []
    for row in picks:
        if not row.get("required_name") and row.get("speaker_id") in keep_names:
            row["required_name"] = keep_names[row["speaker_id"]]
        required = row.get("required_name") or (
            source_meta.get("required_name") if len(picks) == 1 else None
        )
        # Retired names from --drop-names stay reserved unless a keeper reclaims them.
        reserved = set(drop_name_set)
        try:
            name = pick_library_name(set(taken) | set(preview_names) | reserved, required)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        preview_names.append(name)
        dur = row.get("duration")
        dur_s = f" {dur:.2f}s" if dur else ""
        bits = [
            row.get("gender") or "?",
            row.get("accent") or "",
            row.get("age_band") or "",
            row.get("timbre") or "",
            row.get("pace") or "",
        ]
        desc = ", ".join(b for b in bits if b and b not in {"unspecified", "unknown"})
        print(f"  {row['speaker_id']}{dur_s} [{desc}] -> {name}")

    if not args.apply:
        print("dry run; pass --apply to write files (still does not commit or push).")
        return 0

    if not picks:
        print("error: nothing to apply", file=sys.stderr)
        return 2
    applied = apply_batch(picks, used, source_meta, set(taken) | set(drop_name_set), update_app=True)
    for rec in applied:
        print(f"wrote {rec['library_name']}: {rec['reference']} {rec['preview']} ({rec['duration_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
