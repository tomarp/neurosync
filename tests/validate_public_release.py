#!/usr/bin/env python3
"""Check that everything this repository publishes is safe to publish.

The published file set is exactly what git tracks or would track (everything
not excluded by .gitignore). Every published file is checked for:

- row-level participant data (session or participant identifier columns,
  the analysis matrix, raw-data and archive formats);
- private information (home-directory paths, credentials, e-mail addresses,
  exact recording timestamps);
- internal review material.

It also checks that the release manifest (MANIFEST.sha256) matches the files.

    python tests/validate_public_release.py                  # check
    python tests/validate_public_release.py --write-manifest  # after intended changes
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"

REQUIRED = [
    "README.md", "LICENSE", "LICENSE-OUTPUTS.md", "CITATION.cff", "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md", "SECURITY.md", "requirements.txt", "data/README.md",
    "code/run_pipeline.py", "code/workflow.py",
    "studies/pbc_bae/README.md", "studies/pbc_bae/run_analysis.py",
    "studies/pbc_bae/results/pbc/pbc_primary_residualized_associations.csv",
]
TEXT_SUFFIXES = {".py", ".md", ".txt", ".csv", ".json", ".yml", ".yaml", ".cff", ".svg", ".html", ".log"}
FORBIDDEN_NAMES = {"research_curated_analysis_matrix.csv"}
FORBIDDEN_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".edf", ".fif", ".xlsx", ".zip", ".avro", ".task"}
ROW_LEVEL_HEADERS = {"session_id", "participant_id", "start_time_local", "end_time_local",
                     "measurement_date", "measurement_time"}
FORBIDDEN_PATTERNS = {
    "home-directory path": re.compile(r"(?:[A-Za-z]:\\Users\\|/(?:home|Users)/[^/\s]+/)", re.I),
    "credential assignment": re.compile(r"(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*['\"][^'\"]+", re.I),
    "internal review artifact": re.compile(r"reviewer[_ -]?comment|manuscript[_ -]?insertion|response[_ -]?matrix", re.I),
    "internal planning language": re.compile(r"before final submission|project roadmap", re.I),
    # Any date from the data-collection year (sessions ran in 2025). Analysis run dates are allowed.
    "recording-period date": re.compile(r"2025-\d{2}-\d{2}|\b\d{1,2}/\d{1,2}/2025\b"),
    "email address": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
}
# Tables whose date/time columns describe environmental measurements, not people:
# the test-room light measurements used for the manuscript's lighting metrology.
ROW_LEVEL_EXEMPT: set[str] = set()
# Files allowed to contain the patterns above (this file defines them).
PATTERN_EXEMPT = {"tests/validate_public_release.py"}
# Public contact addresses that may appear (e.g. GitHub no-reply).
ALLOWED_EMAILS = re.compile(r"noreply\.github\.com$|^noreply@", re.I)


def published_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p and (ROOT / p).is_file() and p != "MANIFEST.sha256")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-manifest", action="store_true", help="Regenerate MANIFEST.sha256.")
    args = parser.parse_args()

    files = published_files()
    problems: list[str] = []

    for rel in REQUIRED:
        if rel not in files:
            problems.append(f"required file missing: {rel}")

    for rel in files:
        path = ROOT / rel
        if path.name in FORBIDDEN_NAMES:
            problems.append(f"row-level analysis data must not be published: {rel}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"raw-data, model or archive file must not be published: {rel}")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if rel not in PATTERN_EXEMPT:
            for label, pattern in FORBIDDEN_PATTERNS.items():
                for m in pattern.finditer(text):
                    if label == "email address" and ALLOWED_EMAILS.search(m.group()):
                        continue
                    problems.append(f"{label} in {rel}: {m.group()[:60]!r}")
                    break
        if path.suffix.lower() == ".csv" and rel not in ROW_LEVEL_EXEMPT:
            header = next(csv.reader(text.splitlines()), [])
            disclosed = ROW_LEVEL_HEADERS.intersection(h.strip() for h in header)
            if disclosed:
                problems.append(f"row-level columns {sorted(disclosed)} in {rel}")

    if args.write_manifest and not problems:
        MANIFEST.write_text("".join(f"{sha256(ROOT / r)}  {r}\n" for r in files), encoding="utf-8")
    if MANIFEST.exists():
        listed = {}
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
        for rel in sorted(set(files) - set(listed)):
            problems.append(f"not in MANIFEST.sha256: {rel}")
        for rel in sorted(set(listed) - set(files)):
            problems.append(f"in MANIFEST.sha256 but not published: {rel}")
        for rel in sorted(set(files) & set(listed)):
            if sha256(ROOT / rel) != listed[rel]:
                problems.append(f"checksum differs from MANIFEST.sha256: {rel}")
    else:
        problems.append("MANIFEST.sha256 is missing; run with --write-manifest")

    if problems:
        print(f"Public-release validation FAILED ({len(problems)} problems):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"Public-release validation passed: {len(files)} published files, no private data, manifest valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
