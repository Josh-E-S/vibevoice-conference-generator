#!/usr/bin/env python3
"""Measure library previews and references against the -20 LUFS / -1.5 dBTP spec.

Legacy presets (the original 17) are reported as warnings and do not fail the
check. New voices under voices/references and matching public/voices previews
must be in spec or the process exits 1.

Usage:
  python3 scripts/check_voice_levels.py
  python3 scripts/check_voice_levels.py --root . --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from voice_loudness import (  # noqa: E402
    LEGACY_LIBRARY_NAMES,
    LUFS_TOLERANCE,
    SPEC_TRUE_PEAK_DBTP,
    TARGET_LUFS,
    LoudnessError,
    in_spec,
    measure_loudness,
)

AUDIO_SUFFIXES = {".wav", ".m4a", ".mp3", ".flac", ".aac", ".ogg"}


def is_legacy(stem: str, extra_legacy: set[str] | None = None) -> bool:
    names = set(LEGACY_LIBRARY_NAMES)
    if extra_legacy:
        names |= extra_legacy
    return stem in names


def iter_voice_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for folder in (root / "public" / "voices", root / "voices" / "references"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
                files.append(path)
    return files


def classify(path: Path, root: Path, extra_legacy: set[str] | None = None) -> dict:
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    kind = "reference" if "references" in path.parts else "preview"
    legacy = is_legacy(path.stem, extra_legacy)
    rec = {
        "path": rel,
        "name": path.stem,
        "kind": kind,
        "legacy": legacy,
        "lufs": None,
        "true_peak_dbtp": None,
        "in_spec": False,
        "status": "error",
        "detail": "",
    }
    if path.stat().st_size < 200:
        rec["detail"] = "file looks like a Git LFS pointer or is empty"
        rec["status"] = "warn" if legacy else "fail"
        return rec
    try:
        m = measure_loudness(path)
    except LoudnessError as exc:
        rec["detail"] = str(exc)
        rec["status"] = "warn" if legacy else "fail"
        return rec
    rec["lufs"] = m["lufs"]
    rec["true_peak_dbtp"] = m["true_peak_dbtp"]
    rec["in_spec"] = bool(m["in_spec"])
    if rec["in_spec"]:
        rec["status"] = "ok"
        return rec
    reasons = []
    if rec["lufs"] is not None and abs(rec["lufs"] - TARGET_LUFS) > LUFS_TOLERANCE:
        reasons.append(f"loudness {rec['lufs']:.1f} LUFS (want {TARGET_LUFS:.0f} ±{LUFS_TOLERANCE:.0f})")
    if rec["true_peak_dbtp"] is not None and rec["true_peak_dbtp"] > SPEC_TRUE_PEAK_DBTP:
        reasons.append(f"true peak {rec['true_peak_dbtp']:.1f} dBTP (want <= {SPEC_TRUE_PEAK_DBTP})")
    rec["detail"] = "; ".join(reasons) or "out of spec"
    rec["status"] = "warn" if legacy else "fail"
    return rec


def run(root: Path, extra_legacy: set[str] | None = None) -> dict:
    files = iter_voice_files(root)
    results = [classify(p, root, extra_legacy) for p in files]
    fails = [r for r in results if r["status"] == "fail"]
    warns = [r for r in results if r["status"] == "warn"]
    oks = [r for r in results if r["status"] == "ok"]
    return {
        "spec": {
            "target_lufs": TARGET_LUFS,
            "lufs_tolerance": LUFS_TOLERANCE,
            "max_true_peak_dbtp": SPEC_TRUE_PEAK_DBTP,
        },
        "summary": {
            "total": len(results),
            "ok": len(oks),
            "warn": len(warns),
            "fail": len(fails),
        },
        "results": results,
        "ok": not fails,
    }


def format_human(report: dict) -> str:
    spec = report["spec"]
    lines = [
        f"Voice level check: {spec['target_lufs']:.0f} ±{spec['lufs_tolerance']:.0f} LUFS, "
        f"true peak <= {spec['max_true_peak_dbtp']} dBTP",
        f"ok={report['summary']['ok']}  warn(legacy)={report['summary']['warn']}  "
        f"fail(new)={report['summary']['fail']}  total={report['summary']['total']}",
    ]
    for rec in report["results"]:
        if rec["status"] == "ok":
            continue
        tag = "WARN" if rec["status"] == "warn" else "FAIL"
        lufs = "-" if rec["lufs"] is None else f"{rec['lufs']:.1f}"
        tp = "-" if rec["true_peak_dbtp"] is None else f"{rec['true_peak_dbtp']:.1f}"
        lines.append(f"  {tag}  {rec['path']}  I={lufs} LUFS  TP={tp} dBTP  {rec['detail']}")
    if not any(r["status"] != "ok" for r in report["results"]):
        lines.append("  all measured files are in spec")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--json", action="store_true", help="Print the full report as JSON")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    report = run(root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human(report), end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
