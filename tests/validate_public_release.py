#!/usr/bin/env python3
"""Validate that the public package is complete and contains no row-level data."""

from __future__ import annotations

import csv
import hashlib
import re
import sys
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".txt", ".csv", ".json", ".yml", ".yaml", ".cff", ".svg"}
FORBIDDEN_NAMES = {
    "research_curated_analysis_matrix.csv",
}
FORBIDDEN_PATTERNS = {
    "absolute Windows user path": re.compile(r"[A-Za-z]:\\Users\\", re.I),
    "Unix home path": re.compile(r"/(?:home|Users)/[^/\s]+/", re.I),
    "credential assignment": re.compile(r"(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*['\"][^'\"]+", re.I),
    "internal review artifact": re.compile(r"reviewer[_ -]?comment|manuscript[_ -]?insertion|response[_ -]?matrix", re.I),
    "internal planning language": re.compile(r"before final submission|project roadmap|internal work root", re.I),
    "exact ISO timestamp": re.compile(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}"),
    "email address": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
}
ROW_LEVEL_HEADERS = {
    "session_id",
    "participant_id",
    "start_time_local",
    "end_time_local",
    "measurement_date",
    "measurement_time",
}
MANIFEST_EXCLUDES = {"MANIFEST.sha256"}
MANIFEST_EXCLUDED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "generated"}


def fail(message: str) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(1)


def release_files() -> list[Path]:
    """Return files that belong in the portable public-release manifest."""
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name not in MANIFEST_EXCLUDES
        and not MANIFEST_EXCLUDED_PARTS.intersection(path.relative_to(ROOT).parts)
    )


def write_manifest() -> None:
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}"
        for path in release_files()
    ]
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Regenerate MANIFEST.sha256 after intentional release changes.",
    )
    args = parser.parse_args()

    required = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "LICENSE-OUTPUTS.md",
        ROOT / "CITATION.cff",
        ROOT / "CONTRIBUTING.md",
        ROOT / "CODE_OF_CONDUCT.md",
        ROOT / "SECURITY.md",
        ROOT / "docs" / "STUDY_EXTENSIONS.md",
        ROOT / "analysis" / "run_pbc_analysis.py",
        ROOT / "analysis" / "run_design_sensitivity.py",
        ROOT / "results" / "pbc_residualized_associations.csv",
        ROOT / "figures" / "main" / "fig_05_cross_modal_behavioral_convergence.svg",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"missing required public artifact: {path.relative_to(ROOT)}")

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.name in FORBIDDEN_NAMES:
            fail(f"forbidden internal or row-level file: {path.relative_to(ROOT)}")
        if path.suffix.lower() in {".mp4", ".avi", ".mov", ".edf", ".fif", ".xlsx", ".zip"}:
            fail(f"raw-data or archive file is not permitted: {path.relative_to(ROOT)}")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if path.resolve() != Path(__file__).resolve():
            for label, pattern in FORBIDDEN_PATTERNS.items():
                if pattern.search(text):
                    fail(f"{label} found in {path.relative_to(ROOT)}")
        if path.suffix.lower() == ".csv":
            header = next(csv.reader(text.splitlines()), [])
            disclosed = ROW_LEVEL_HEADERS.intersection(header)
            if disclosed:
                fail(f"row-level columns {sorted(disclosed)} found in {path.relative_to(ROOT)}")

    figures = list((ROOT / "figures").rglob("*.svg"))
    if len(figures) != 10:
        fail(f"expected 10 SVG publication assets, found {len(figures)}")

    manifest = ROOT / "MANIFEST.sha256"
    if args.write_manifest:
        write_manifest()
    if manifest.exists():
        manifested: set[str] = set()
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            expected, relative = line.split("  ", 1)
            if relative in manifested:
                fail(f"duplicate manifest entry: {relative}")
            manifested.add(relative)
            artifact = ROOT / relative
            if not artifact.is_file():
                fail(f"manifest artifact is missing: {relative}")
            actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if actual != expected:
                fail(f"checksum mismatch: {relative}")
        expected_paths = {path.relative_to(ROOT).as_posix() for path in release_files()}
        missing = expected_paths - manifested
        extra = manifested - expected_paths
        if missing or extra:
            fail(
                "manifest inventory mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

    print(f"Public-release validation passed: {len(figures)} SVG figures, no prohibited files or patterns, and valid checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
