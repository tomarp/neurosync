"""Shared engine for running NEUROSYNC analysis steps.

The analysis modules were written to read and write one flat working folder
(the "cache"). This engine:

1. restores the inputs a step needs from the project folders into the cache;
2. runs the module on the cache;
3. copies the module's outputs to their final, human-readable locations.

So the project folders are the single source of truth, and the cache is
temporary. Every output location is declared here (shared processing) or in a
study's ``run_analysis.py`` (study-specific analyses).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "code"
DATA = REPO / "data"
RAW = DATA / "raw"
DATASET = DATA / "dataset"
PROCESSED = DATA / "processed"

IGNORE = {".DS_Store"}


@dataclass(frozen=True)
class Out:
    """One output: a file or folder in the cache, copied into a folder under the step's root."""
    cache_path: str
    dest_dir: str


@dataclass
class Step:
    name: str
    description: str
    script: Path
    outputs: list[Out]
    check: str  # a file (relative to the root) that must exist after a successful run
    args: Callable[["Context"], list[str]] = lambda ctx: []
    passes_outputs_arg: bool = True  # the module accepts --outputs <cache>
    workdir: str | None = None  # run the script inside this cache subfolder (for scripts that write to their working directory)


@dataclass
class Context:
    """Settings available to steps when they build their command line."""
    cache: Path
    sessions: Path = DATASET / "sessions"
    dataset: Path = DATASET
    raw: Path = RAW
    processed: Path = PROCESSED
    bootstrap_iters: int = 1000
    extra: dict = field(default_factory=dict)


def _files(cache_dir: str, names: Iterable[str], dest_dir: str) -> list[Out]:
    return [Out(f"{cache_dir}/{n}", dest_dir) for n in names]


def _shared(cache: Path) -> list[str]:
    return ["--metadata-matrix", str(cache / "matrices/metadata/session_metadata_matrix.csv"),
            "--timeline-matrix", str(cache / "matrices/timeline/timeline_phase_matrix.csv")]


# --- Shared processing: data/dataset -> data/processed --------------------------------------------

PROCESSING_STEPS: list[Step] = [
    Step("raw_inventory", "Inventory of every session file and stream",
         CODE / "process/discover_raw_files.py",
         [*_files("inventory", ["raw_file_inventory.csv", "session_stream_inventory.csv",
                                "missing_file_inventory.csv", "csv_profile_inventory.csv"], "raw_inventory/inventory"),
          Out("inventory/discovery_summary.json", "raw_inventory/validation")],
         "raw_inventory/inventory/raw_file_inventory.csv",
         lambda c: ["--sessions", str(c.sessions)]),
    Step("session_metadata", "Session metadata matrix and QC",
         CODE / "process/session_metadata.py",
         [Out("matrices/metadata", "session_metadata/matrices"),
          Out("qc/metadata", "session_metadata/qc"),
          Out("validation/metadata_validation_report.json", "session_metadata/validation"),
          Out("figures_svg/metadata", "session_metadata/figures"),
          Out("report_fragments/metadata_fragment.html", "session_metadata/report_fragments")],
         "session_metadata/matrices/session_metadata_matrix.csv",
         lambda c: ["--sessions", str(c.sessions)]),
    Step("protocol_timeline", "Reconstructed protocol phases per session",
         CODE / "process/protocol_timeline.py",
         [Out("matrices/timeline", "protocol_timeline/matrices"),
          Out("qc/timeline", "protocol_timeline/qc"),
          Out("validation/timeline_validation_report.json", "protocol_timeline/validation"),
          Out("figures_svg/timeline", "protocol_timeline/figures"),
          Out("report_fragments/timeline_fragment.html", "protocol_timeline/report_fragments")],
         "protocol_timeline/matrices/timeline_phase_matrix.csv",
         lambda c: ["--sessions", str(c.sessions)]),
    Step("surveys", "Survey items, scores and change scores",
         CODE / "process/surveys.py",
         [Out("inventory/survey_raw_inventory.csv", "surveys/inventory"),
          Out("matrices/surveys", "surveys/matrices"),
          Out("qc/surveys", "surveys/qc"),
          Out("validation/survey_validation_report.json", "surveys/validation"),
          Out("figures_svg/surveys", "surveys/figures"),
          Out("report_fragments/surveys_fragment.html", "surveys/report_fragments")],
         "surveys/matrices/survey_item_long.csv",
         lambda c: ["--sessions", str(c.sessions), *_shared(c.cache)]),
    Step("wearable", "Empatica minute- and phase-level features",
         CODE / "process/wearable.py",
         [Out("inventory/empatica_raw_inventory.csv", "wearable/inventory"),
          Out("matrices/empatica", "wearable/matrices"),
          Out("qc/empatica", "wearable/qc"),
          Out("validation/empatica_validation_report.json", "wearable/validation"),
          Out("figures_svg/empatica", "wearable/figures"),
          Out("report_fragments/empatica_fragment.html", "wearable/report_fragments")],
         "wearable/matrices/empatica_phase_features.csv",
         lambda c: ["--sessions", str(c.sessions), *_shared(c.cache)]),
    Step("eeg", "Muse EEG epoch QC and phase-level spectral features",
         CODE / "process/eeg.py",
         [Out("inventory/eeg_raw_inventory.csv", "eeg/inventory"),
          Out("matrices/eeg", "eeg/matrices"),
          Out("qc/eeg", "eeg/qc"),
          Out("validation/eeg_validation_report.json", "eeg/validation"),
          Out("figures_svg/eeg", "eeg/figures"),
          Out("report_fragments/eeg_fragment.html", "eeg/report_fragments")],
         "eeg/matrices/eeg_phase_features.csv",
         lambda c: ["--sessions", str(c.sessions), *_shared(c.cache)]),
    Step("video_timecode", "Video timecode OCR, frame sampling and phase coverage",
         CODE / "process/video_timecode.py",
         [Out("inventory/video_inventory.csv", "video_timecode/inventory"),
          *_files("qc/video", ["video_qc_matrix.csv", "video_timecode_qc.csv",
                               "video_frame_sampling_log.csv", "video_phase_coverage.csv"], "video_timecode/qc"),
          *_files("matrices/video", ["video_sample_qc_features.csv", "video_phase_qc_features.csv"],
                  "video_timecode/matrices"),
          Out("validation/video_qc_validation_report.json", "video_timecode/validation"),
          Out("figures_svg/video", "video_timecode/figures"),
          Out("report_fragments/video_qc_fragment.html", "video_timecode/report_fragments")],
         "video_timecode/matrices/video_sample_qc_features.csv",
         lambda c: ["--sessions", str(c.sessions), *_shared(c.cache),
                    "--sample-every-sec", "5", "--enable-ocr", "--require-timecode",
                    "--timecode-crop", "0,0,430,90", "--timecode-max-drift-sec", "30",
                    "--timecode-local-backward-repair-sec", "90", "--timecode-join-reset-min-sec", "90"]),
    Step("video_behavior", "Face, hand and pose features from video",
         CODE / "process/video_behavior.py",
         [*_files("matrices/video", ["video_behavior_frame_features.csv", "video_behavior_phase_features.csv"],
                  "video_behavior/matrices"),
          Out("qc/video/video_behavior_model_qc.csv", "video_behavior/qc"),
          Out("validation/video_behavior_validation_report.json", "video_behavior/validation"),
          Out("figures_svg/video_behavior", "video_behavior/figures"),
          Out("report_fragments/video_behavior_fragment.html", "video_behavior/report_fragments")],
         "video_behavior/matrices/video_behavior_phase_features.csv",
         lambda c: ["--sessions", str(c.sessions), *_shared(c.cache),
                    "--video-sample-features", str(c.cache / "matrices/video/video_sample_qc_features.csv"),
                    "--video-qc-matrix", str(c.cache / "qc/video/video_qc_matrix.csv"),
                    "--video-timecode-qc", str(c.cache / "qc/video/video_timecode_qc.csv"),
                    "--video-phase-coverage", str(c.cache / "qc/video/video_phase_coverage.csv"),
                    "--resize-width", "640", "--min-video-qc-level", "low_confidence",
                    "--mediapipe-backend", "tasks",
                    "--mediapipe-task-model", str(CODE / "models/holistic_landmarker.task")]),
    Step("multimodal", "Join all streams into session- and phase-level matrices",
         CODE / "integrate/multimodal.py",
         [Out("matrices/multimodal", "multimodal/matrices"),
          *_files("qc/multimodal", ["multimodal_phase_qc_matrix.csv", "multimodal_session_qc_matrix.csv",
                                    "multimodal_stream_availability.csv"], "multimodal/qc"),
          Out("validation/multimodal_integration_validation_report.json", "multimodal/validation"),
          *_files("figures_svg/multimodal", ["fig_multimodal_core_phase_inclusion_by_phase.svg",
                                             "fig_multimodal_feature_missingness_top30.svg",
                                             "fig_multimodal_phase_missingness.svg",
                                             "fig_multimodal_stream_availability.svg",
                                             "fig_multimodal_stream_availability_by_session.svg"], "multimodal/figures"),
          Out("report_fragments/multimodal_fragment.html", "multimodal/report_fragments")],
         "multimodal/matrices/multimodal_phase_features.csv"),
    Step("multimodal_checks", "Consistency checks on the joined matrices (320 phases, 40 sessions, 208 strict rows)",
         CODE / "integrate/validate_multimodal.py",
         [*_files("qc/multimodal", ["integrated_output_validation_checks.csv",
                                    "integrated_stream_missingness_summary.csv"], "multimodal/qc"),
          Out("validation/integrated_output_validation_report.json", "multimodal/validation"),
          *_files("figures_svg/multimodal", ["fig_integrated_inclusion_counts.svg",
                                             "fig_integrated_missingness_by_stream.svg"], "multimodal/figures"),
          Out("report_fragments/integrated_validation_fragment.html", "multimodal/report_fragments")],
         "multimodal/validation/integrated_output_validation_report.json"),
]

RUN_LOGS = [Out("logs/pipeline_run_manifest.json", "_run_logs"), Out("logs/warnings.csv", "_run_logs")]


# --- Engine -----------------------------------------------------------------------------------------

def _iter_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.name not in IGNORE:
            yield path
    elif path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.name not in IGNORE and not p.name.startswith("._"):
                yield p


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)


def sync(step: Step, cache: Path, root: Path) -> list[Path]:
    """Copy a step's outputs from the cache into their final folders under root."""
    written = []
    for o in step.outputs:
        src = cache / o.cache_path
        dest = root / o.dest_dir
        if src.is_file():
            _copy(src, dest / src.name)
            written.append(dest / src.name)
        elif src.is_dir():
            for f in _iter_files(src):
                _copy(f, dest / f.relative_to(src))
                written.append(dest / f.relative_to(src))
    return written


def restore(steps: Iterable[Step], cache: Path, root: Path) -> int:
    """Copy outputs back from their final folders into the cache (inverse of sync)."""
    n = 0
    for step in steps:
        for o in step.outputs:
            dest = root / o.dest_dir
            src_rel = Path(o.cache_path)
            if src_rel.suffix:
                f = dest / src_rel.name
                if f.is_file():
                    _copy(f, cache / src_rel)
                    n += 1
            elif dest.is_dir():
                for f in _iter_files(dest):
                    _copy(f, cache / src_rel / f.relative_to(dest))
                    n += 1
    return n


def run_steps(steps: list[Step], root: Path, ctx: Context, *, restore_from: list[tuple[list[Step], Path]],
              log_dir: Path, dry_run: bool = False) -> int:
    """Restore inputs, run each step, and copy its outputs to root."""
    if not dry_run:
        restored = sum(restore(s, ctx.cache, r) for s, r in restore_from)
        print(f"Restored {restored} input files into the cache {ctx.cache}")
    record = []
    for step in steps:
        cmd = [sys.executable, str(step.script)]
        if step.passes_outputs_arg:
            cmd += ["--outputs", str(ctx.cache)]
        cmd += step.args(ctx)
        print(f"\n=== {step.name}: {step.description}\n{' '.join(cmd)}", flush=True)
        if dry_run:
            continue
        started = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        cwd = ctx.cache.parent  # so the scripts' relative defaults ("outputs/...") point into the cache
        if step.workdir:
            cwd = ctx.cache / step.workdir
            cwd.mkdir(parents=True, exist_ok=True)
        code = subprocess.run(cmd, cwd=cwd).returncode
        if code != 0:
            print(f"FAILED: {step.name} (exit {code})")
            return code
        sync(step, ctx.cache, root)
        if not (root / step.check).exists():
            print(f"FAILED: {step.name} did not produce {step.check}")
            return 1
        record.append({"step": step.name, "started_utc": started, "script": str(step.script.relative_to(REPO))})
    if not dry_run and record:
        log_dir.mkdir(parents=True, exist_ok=True)
        for o in RUN_LOGS:
            src = ctx.cache / o.cache_path
            if src.is_file():
                _copy(src, log_dir / src.name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (log_dir / f"run_{stamp}.json").write_text(json.dumps({"steps": record}, indent=2))
    return 0


def new_cache(path: Path | None) -> Path:
    """Return the working folder <base>/outputs (base: the given folder or a new temporary one).

    The folder is called "outputs" and scripts run from its parent, because the
    processing scripts' default input paths are relative ("outputs/matrices/...").
    """
    base = path if path is not None else Path(tempfile.mkdtemp(prefix="neurosync_cache_"))
    cache = base / "outputs"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def cleanup_cache(cache: Path, requested: Path | None) -> None:
    """Delete the cache if it was a temporary one."""
    if requested is None and cache.parent.name.startswith("neurosync_cache_"):
        shutil.rmtree(cache.parent, ignore_errors=True)


def select(steps: list[Step], only: list[str] | None, start: str | None) -> list[Step]:
    names = [s.name for s in steps]
    for n in (only or []) + ([start] if start else []):
        if n not in names:
            raise SystemExit(f"Unknown step '{n}'. Steps: {', '.join(names)}")
    if only:
        return [s for s in steps if s.name in only]
    if start:
        return steps[names.index(start):]
    return steps


# --- Study runner -----------------------------------------------------------------------------------

def study_main(study: Path, steps: list[Step], processing: list[str], doc: str) -> int:
    """Command line shared by every studies/<study>/run_analysis.py.

    By default the full chain runs: data/dataset -> the shared processing steps this study needs
    (into data/processed) -> the study's analyses (into studies/<study>/).
    """
    import argparse

    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="List the processing steps and analyses, then exit.")
    p.add_argument("--step", action="append", help="Run only this analysis (repeatable); implies --from-processed.")
    p.add_argument("--from", dest="start", help="Run this analysis and all later ones; implies --from-processed.")
    p.add_argument("--from-processed", action="store_true",
                   help="Skip the shared processing and start from the existing data/processed.")
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--output", type=Path, default=study, help="Study folder to write into (default: the study folder).")
    p.add_argument("--cache", type=Path, default=None, help="Working cache (default: a temporary folder, deleted afterwards).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    needed = [s for s in PROCESSING_STEPS if s.name in processing]
    if args.list:
        print("1. Shared processing (data/dataset -> data/processed):")
        for s in needed:
            print(f"   {s.name:22s} {s.description}")
        print(f"2. Analyses ({study.name}):")
        for s in steps:
            print(f"   {s.name:22s} {s.description}")
        return 0

    ctx = Context(cache=new_cache(args.cache), sessions=args.dataset / "sessions", dataset=args.dataset,
                  raw=args.raw, processed=args.processed, extra={"study": args.output})
    code = 0
    if not (args.from_processed or args.step or args.start):
        print(f"== Shared processing for {study.name}: {', '.join(s.name for s in needed)}")
        code = run_steps(needed, args.processed, ctx, restore_from=[(PROCESSING_STEPS, args.processed)],
                         log_dir=args.processed / "_run_logs", dry_run=args.dry_run)
    if code == 0:
        print(f"== Analyses for {study.name}")
        code = run_steps(select(steps, args.step, args.start), args.output, ctx,
                         restore_from=[(PROCESSING_STEPS, args.processed), (steps, args.output)],
                         log_dir=args.output / "results/_run_logs", dry_run=args.dry_run)
    cleanup_cache(ctx.cache, args.cache)
    return code
