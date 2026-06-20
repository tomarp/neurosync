#!/usr/bin/env python3
"""
NEUROSYNC Script 06a: Video QC, Frame Sampling, and Overlay Timecode Validation

Purpose
-------
Process large NEUROSYNC video files locally and safely without exporting frames by default.
This script performs the first video layer only:

1. Video inventory and metadata extraction.
2. Sparse frame sampling.
3. Top-left overlay timecode parsing, if OCR is enabled.
4. Frame-level QC features: brightness, blur, frame-difference motion proxy.
5. Phase assignment using either parsed overlay timecode or relative video time fallback.
6. Phase-level video coverage/QC summaries.
7. SVG QC figures and HTML report fragment.

Important scientific policy
---------------------------
- Raw video files remain local and are not copied.
- No full-frame image export is performed unless explicitly enabled.
- Video timing is treated as evidence-based only if the visible overlay timestamp is parsed
  and validated. Otherwise, relative video time is used with an explicit QC assumption.
- This script does NOT perform gesture, facial, pose, or expression recognition. That belongs
  to 06b_run_video_behavior.py after video QC passes.

Expected video context
----------------------
- Video captured with CZUR HD webcam.
- Sitting participant performing computer tasks.
- Recorded using OBS Studio with VLC time-mark extension.
- Visible overlay timestamp at top-left, format: dd/mm/yyyy hh:mm:ss.

Inputs
------
dataset/sessions/<session_id>/video/session_video.mkv
outputs/matrices/metadata/session_metadata_matrix.csv
outputs/matrices/timeline/timeline_phase_matrix.csv

Outputs
-------
outputs/inventory/video_inventory.csv
outputs/qc/video/video_qc_matrix.csv
outputs/qc/video/video_timecode_qc.csv
outputs/qc/video/video_frame_sampling_log.csv
outputs/qc/video/video_phase_coverage.csv
outputs/matrices/video/video_sample_qc_features.csv
outputs/matrices/video/video_phase_qc_features.csv
outputs/validation/video_qc_validation_report.json
outputs/figures_svg/video/fig_video_duration_by_session.svg
outputs/figures_svg/video/fig_video_timecode_parse_rate.svg
outputs/figures_svg/video/fig_video_phase_coverage.svg
outputs/report_fragments/video_qc_fragment.html

Recommended run
---------------
python pipeline/06a_run_video_qc.py \
  --sessions dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv \
  --sample-every-sec 5

Optional OCR run
----------------
Only after installing Tesseract and pytesseract:

python pipeline/06a_run_video_qc.py \
  --sessions dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv \
  --sample-every-sec 5 \
  --enable-ocr \
  --timecode-crop 0,0,430,90
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


LOCAL_TIMEZONE = "Europe/Rome"
VIDEO_FILENAME = "session_video.mkv"

QC_PASS = "pass"
QC_WARNING = "warning"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

COVERAGE_THRESHOLDS = {
    "pass": 80.0,
    "warning": 60.0,
    "low_confidence": 50.0,
}

VALID_QC_FLAGS = {
    QC_PASS,
    QC_WARNING,
    "corrected",
    QC_LOW_CONFIDENCE,
    QC_EXCLUDE,
    QC_FAIL,
}


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class VideoInventoryRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str
    file_exists: bool
    file_size_bytes: int | None
    readable: bool
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    duration_sec: float | None
    duration_min: float | None
    sample_every_sec: float
    expected_sampled_frames: int | None
    read_status: str


@dataclass
class VideoQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_exists: bool
    readable: bool
    fps: float | None
    frame_count: int | None
    duration_sec: float | None
    width: int | None
    height: int | None
    n_sample_targets: int
    n_frames_attempted: int
    n_frames_readable: int
    frame_read_success_pct: float
    ocr_enabled: bool
    timecode_parse_success_pct: float | None
    timecode_monotonic: bool | None
    median_abs_timecode_drift_sec: float | None
    max_abs_timecode_drift_sec: float | None
    phase_assignment_agreement_pct: float | None
    video_timing_model: str
    qc_flag: str
    qc_reason: str


@dataclass
class VideoSamplingLogRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    sample_index: int
    target_relative_time_sec: float
    target_frame_index: int
    actual_frame_index: int | None
    frame_readable: bool
    read_error: str | None


@dataclass
class VideoTimecodeQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    sample_index: int
    frame_index: int | None
    video_relative_time_sec: float
    overlay_timecode_raw: str | None
    overlay_timecode_parsed_local: str | None
    overlay_timecode_parse_success: bool
    expected_time_from_first_overlay_local: str | None
    timecode_drift_sec: float | None
    overlay_timecode_monotonic_so_far: bool | None
    phase_order_from_overlay: int | None
    phase_name_from_overlay: str | None
    phase_order_from_relative_time: int | None
    phase_name_from_relative_time: str | None
    phase_assignment_agreement: bool | None
    ocr_enabled: bool
    ocr_crop_xywh: str | None
    timing_note: str


@dataclass
class VideoSampleQCFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    sample_index: int
    frame_index: int | None
    video_relative_time_sec: float
    timestamp_model: str
    assigned_time_local: str | None
    phase_order: int | None
    phase_name: str | None
    phase_type: str | None
    frame_readable: bool
    frame_width_processed: int | None
    frame_height_processed: int | None
    brightness_mean: float | None
    brightness_sd: float | None
    blur_laplacian_var: float | None
    motion_absdiff_mean: float | None
    timecode_parse_success: bool
    qc_flag: str
    qc_reason: str


@dataclass
class VideoPhaseCoverageRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    phase_order: int
    phase_name: str
    phase_type: str
    start_time_local: str
    end_time_local: str
    duration_sec: float
    sample_every_sec: float
    expected_sampled_frames: int
    n_sampled_frames: int
    n_readable_frames: int
    n_timecode_parsed_frames: int
    frame_coverage_pct: float
    readable_frame_pct: float
    timecode_parse_pct: float | None
    timing_model_used: str
    qc_flag: str
    qc_reason: str


@dataclass
class VideoPhaseQCFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    phase_order: int
    phase_name: str
    phase_type: str
    start_time_local: str
    end_time_local: str
    duration_min: float
    video_sampled_frames_n: int
    video_readable_frames_n: int
    video_frame_coverage_pct: float
    video_readable_frame_pct: float
    video_timecode_parse_pct: float | None
    video_brightness_mean: float | None
    video_brightness_sd: float | None
    video_blur_laplacian_var_mean: float | None
    video_motion_absdiff_mean: float | None
    video_timing_model: str
    video_qc_flag: str
    video_qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "inventory",
        "matrices/video",
        "qc/video",
        "validation",
        "figures_svg/video",
        "report_fragments",
        "logs",
    ]:
        (outputs / sub).mkdir(parents=True, exist_ok=True)


def write_csv_dataclass(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def append_warnings(outputs: Path, warnings: list[WarningRow]) -> None:
    path = outputs / "logs" / "warnings.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.exists() and path.stat().st_size > 0
    fieldnames = list(asdict(WarningRow("", "", "", None, None, "")).keys())
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        for row in warnings:
            writer.writerow(asdict(row))


def safe_float(value: Any, digits: int = 6) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    return round(x, digits)


def safe_int(value: Any) -> int | None:
    try:
        x = int(round(float(value)))
    except Exception:
        return None
    return x


def parse_crop(crop_text: str | None) -> tuple[int, int, int, int] | None:
    if crop_text is None:
        return None
    parts = [p.strip() for p in crop_text.split(",")]
    if len(parts) != 4:
        raise ValueError("--timecode-crop must be formatted as x,y,w,h")
    x, y, w, h = [int(p) for p in parts]
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise ValueError("--timecode-crop requires x>=0, y>=0, w>0, h>0")
    return x, y, w, h


def parse_timestamp_local(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        try:
            return ts.tz_localize(LOCAL_TIMEZONE, nonexistent="shift_forward", ambiguous="NaT")
        except Exception:
            return None
    return ts.tz_convert(LOCAL_TIMEZONE)


def iso_or_none(ts: Any) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).isoformat()


def parse_overlay_ddmmyyyy_hhmmss(text: str | None) -> pd.Timestamp | None:
    if not text:
        return None
    # OCR can return noisy characters. Keep digits, separators, spaces.
    t = text.strip()
    t = t.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    # Find dd/mm/yyyy hh:mm:ss or dd-mm-yyyy hh:mm:ss
    match = re.search(
        r"(?P<d>\d{1,2})[\/\-.](?P<m>\d{1,2})[\/\-.](?P<y>\d{4})\s+(?P<h>\d{1,2})[:\.](?P<mi>\d{1,2})[:\.](?P<s>\d{1,2})",
        t,
    )
    if not match:
        return None
    try:
        d = int(match.group("d"))
        m = int(match.group("m"))
        y = int(match.group("y"))
        h = int(match.group("h"))
        mi = int(match.group("mi"))
        s = int(match.group("s"))
        ts = pd.Timestamp(year=y, month=m, day=d, hour=h, minute=mi, second=s)
        return ts.tz_localize(LOCAL_TIMEZONE)
    except Exception:
        return None


def preprocess_timecode_crop(frame_bgr: np.ndarray, crop_xywh: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = crop_xywh
    crop = frame_bgr[y : y + h, x : x + w]
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Upscale for OCR clarity.
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    # Increase contrast.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def try_ocr_timecode(
    frame_bgr: np.ndarray,
    crop_xywh: tuple[int, int, int, int] | None,
    enable_ocr: bool,
    pytesseract_module: Any | None,
) -> tuple[str | None, pd.Timestamp | None]:
    if not enable_ocr or pytesseract_module is None or crop_xywh is None:
        return None, None
    try:
        crop_img = preprocess_timecode_crop(frame_bgr, crop_xywh)
        config = "--psm 7 -c tessedit_char_whitelist=0123456789/:.- "
        raw = pytesseract_module.image_to_string(crop_img, config=config)
        raw = raw.strip()
        parsed = parse_overlay_ddmmyyyy_hhmmss(raw)
        return raw, parsed
    except Exception:
        return None, None


def resize_keep_aspect(frame_bgr: np.ndarray, target_width: int | None) -> np.ndarray:
    if target_width is None or target_width <= 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w <= target_width:
        return frame_bgr
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (target_width, new_h), interpolation=cv2.INTER_AREA)


def compute_frame_qc_features(frame_bgr: np.ndarray, prev_gray: np.ndarray | None, resize_width: int | None) -> tuple[dict[str, Any], np.ndarray]:
    proc = resize_keep_aspect(frame_bgr, resize_width)
    gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
    brightness_mean = safe_float(np.mean(gray))
    brightness_sd = safe_float(np.std(gray, ddof=1)) if gray.size > 1 else 0.0
    blur_var = safe_float(cv2.Laplacian(gray, cv2.CV_64F).var())

    motion = None
    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = cv2.absdiff(gray, prev_gray)
        motion = safe_float(np.mean(diff))

    return {
        "frame_width_processed": int(proc.shape[1]),
        "frame_height_processed": int(proc.shape[0]),
        "brightness_mean": brightness_mean,
        "brightness_sd": brightness_sd,
        "blur_laplacian_var": blur_var,
        "motion_absdiff_mean": motion,
    }, gray


def get_video_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"readable": False, "read_status": "missing"}
    if path.stat().st_size == 0:
        return {"readable": False, "read_status": "present_empty"}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {"readable": False, "read_status": "opencv_open_failed"}

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    duration_sec = frame_count / fps if fps and fps > 0 and frame_count > 0 else None
    cap.release()

    if not fps or fps <= 0:
        return {
            "readable": False,
            "read_status": "invalid_fps",
            "fps": safe_float(fps),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
        }

    return {
        "readable": True,
        "read_status": "readable",
        "fps": round(fps, 6),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(float(duration_sec), 6) if duration_sec is not None else None,
    }


def coverage_flag(coverage_pct: float) -> tuple[str, str]:
    if coverage_pct >= COVERAGE_THRESHOLDS["pass"]:
        return QC_PASS, "coverage_strong"
    if coverage_pct >= COVERAGE_THRESHOLDS["warning"]:
        return QC_WARNING, "coverage_usable_with_warning"
    if coverage_pct >= COVERAGE_THRESHOLDS["low_confidence"]:
        return QC_LOW_CONFIDENCE, "coverage_low_confidence"
    return QC_EXCLUDE, "insufficient_phase_coverage"


def assign_phase_by_time(ts: pd.Timestamp | None, phases: pd.DataFrame) -> tuple[int | None, str | None, str | None]:
    if ts is None or pd.isna(ts):
        return None, None, None
    for _, phase in phases.iterrows():
        start = parse_timestamp_local(phase["start_time_local"])
        end = parse_timestamp_local(phase["end_time_local"])
        if start is None or end is None:
            continue
        if start <= ts < end:
            return int(phase["phase_order"]), str(phase["phase_name"]), str(phase["phase_type"])
    return None, None, None


def expected_sample_count_for_interval(duration_sec: float, sample_every_sec: float) -> int:
    if duration_sec <= 0 or sample_every_sec <= 0:
        return 0
    return int(math.ceil(duration_sec / sample_every_sec))


def maybe_import_pytesseract(enable_ocr: bool) -> Any | None:
    if not enable_ocr:
        return None
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "OCR requested with --enable-ocr, but the tesseract executable was not found. "
            "Install it first, or run without --enable-ocr."
        )
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "OCR requested with --enable-ocr, but pytesseract is not installed. "
            "Install it first, or run without --enable-ocr."
        ) from exc
    return pytesseract


def sample_video_session(
    meta: pd.Series,
    sessions_root: Path,
    timeline_df: pd.DataFrame,
    sample_every_sec: float,
    max_frames_per_video: int | None,
    resize_width: int,
    enable_ocr: bool,
    crop_xywh: tuple[int, int, int, int] | None,
    pytesseract_module: Any | None,
    warnings: list[WarningRow],
) -> tuple[
    VideoInventoryRow,
    VideoQCRow,
    list[VideoSamplingLogRow],
    list[VideoTimecodeQCRow],
    list[VideoSampleQCFeatureRow],
    list[VideoPhaseCoverageRow],
    list[VideoPhaseQCFeatureRow],
]:
    session_id = str(meta["session_id"])
    participant_id = str(meta["participant_id"])
    light_condition = str(meta["light_condition"])
    time_cluster = str(meta["time_cluster"])
    video_path = sessions_root / session_id / "video" / VIDEO_FILENAME
    file_exists = video_path.exists()
    file_size = video_path.stat().st_size if file_exists else None
    metadata = get_video_metadata(video_path)

    readable = bool(metadata.get("readable", False))
    fps = metadata.get("fps")
    frame_count = metadata.get("frame_count")
    width = metadata.get("width")
    height = metadata.get("height")
    duration_sec = metadata.get("duration_sec")
    duration_min = safe_float(duration_sec / 60.0) if duration_sec is not None else None
    expected_samples = (
        expected_sample_count_for_interval(float(duration_sec), sample_every_sec)
        if duration_sec is not None and readable
        else None
    )

    if max_frames_per_video is not None and expected_samples is not None:
        expected_samples = min(expected_samples, max_frames_per_video)

    inventory = VideoInventoryRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        file_path=str(video_path),
        file_exists=file_exists,
        file_size_bytes=file_size,
        readable=readable,
        fps=safe_float(fps),
        frame_count=safe_int(frame_count),
        width=safe_int(width),
        height=safe_int(height),
        duration_sec=safe_float(duration_sec),
        duration_min=duration_min,
        sample_every_sec=sample_every_sec,
        expected_sampled_frames=expected_samples,
        read_status=str(metadata.get("read_status", "unknown")),
    )

    sampling_rows: list[VideoSamplingLogRow] = []
    timecode_rows: list[VideoTimecodeQCRow] = []
    sample_feature_rows: list[VideoSampleQCFeatureRow] = []
    phase_cov_rows: list[VideoPhaseCoverageRow] = []
    phase_feature_rows: list[VideoPhaseQCFeatureRow] = []

    session_phases = timeline_df[timeline_df["session_id"] == session_id].copy()
    session_phases = session_phases.sort_values("phase_order")
    timeline_start = parse_timestamp_local(session_phases["start_time_local"].iloc[0]) if not session_phases.empty else None

    if not readable:
        qc = VideoQCRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_exists=file_exists,
            readable=False,
            fps=safe_float(fps),
            frame_count=safe_int(frame_count),
            duration_sec=safe_float(duration_sec),
            width=safe_int(width),
            height=safe_int(height),
            n_sample_targets=0,
            n_frames_attempted=0,
            n_frames_readable=0,
            frame_read_success_pct=0.0,
            ocr_enabled=enable_ocr,
            timecode_parse_success_pct=None,
            timecode_monotonic=None,
            median_abs_timecode_drift_sec=None,
            max_abs_timecode_drift_sec=None,
            phase_assignment_agreement_pct=None,
            video_timing_model="video_unreadable",
            qc_flag=QC_FAIL,
            qc_reason=str(metadata.get("read_status", "video_unreadable")),
        )
        return inventory, qc, sampling_rows, timecode_rows, sample_feature_rows, phase_cov_rows, phase_feature_rows

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        qc = VideoQCRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_exists=file_exists,
            readable=False,
            fps=safe_float(fps),
            frame_count=safe_int(frame_count),
            duration_sec=safe_float(duration_sec),
            width=safe_int(width),
            height=safe_int(height),
            n_sample_targets=0,
            n_frames_attempted=0,
            n_frames_readable=0,
            frame_read_success_pct=0.0,
            ocr_enabled=enable_ocr,
            timecode_parse_success_pct=None,
            timecode_monotonic=None,
            median_abs_timecode_drift_sec=None,
            max_abs_timecode_drift_sec=None,
            phase_assignment_agreement_pct=None,
            video_timing_model="opencv_reopen_failed",
            qc_flag=QC_FAIL,
            qc_reason="opencv_reopen_failed",
        )
        return inventory, qc, sampling_rows, timecode_rows, sample_feature_rows, phase_cov_rows, phase_feature_rows

    assert fps is not None and duration_sec is not None and frame_count is not None
    target_times = np.arange(0.0, float(duration_sec), float(sample_every_sec))
    if max_frames_per_video is not None:
        target_times = target_times[:max_frames_per_video]

    iterator = enumerate(target_times)
    if tqdm is not None:
        iterator = enumerate(tqdm(target_times, desc=f"video QC {session_id}", leave=False))

    prev_gray = None
    first_overlay_ts: pd.Timestamp | None = None
    previous_overlay_ts: pd.Timestamp | None = None
    monotonic_so_far: bool | None = None

    for sample_index, target_sec in iterator:
        target_frame_index = int(round(target_sec * float(fps)))
        target_frame_index = min(max(0, target_frame_index), int(frame_count) - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_index)
        ret, frame = cap.read()
        actual_frame_index = safe_int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        # OpenCV returns next frame position after read, so actual decoded index is next-1.
        if actual_frame_index is not None:
            actual_frame_index = max(0, actual_frame_index - 1)

        if not ret or frame is None:
            sampling_rows.append(
                VideoSamplingLogRow(
                    session_id=session_id,
                    participant_id=participant_id,
                    light_condition=light_condition,
                    time_cluster=time_cluster,
                    sample_index=int(sample_index),
                    target_relative_time_sec=round(float(target_sec), 6),
                    target_frame_index=int(target_frame_index),
                    actual_frame_index=actual_frame_index,
                    frame_readable=False,
                    read_error="frame_read_failed",
                )
            )
            timecode_rows.append(
                VideoTimecodeQCRow(
                    session_id=session_id,
                    participant_id=participant_id,
                    light_condition=light_condition,
                    time_cluster=time_cluster,
                    sample_index=int(sample_index),
                    frame_index=actual_frame_index,
                    video_relative_time_sec=round(float(target_sec), 6),
                    overlay_timecode_raw=None,
                    overlay_timecode_parsed_local=None,
                    overlay_timecode_parse_success=False,
                    expected_time_from_first_overlay_local=None,
                    timecode_drift_sec=None,
                    overlay_timecode_monotonic_so_far=monotonic_so_far,
                    phase_order_from_overlay=None,
                    phase_name_from_overlay=None,
                    phase_order_from_relative_time=None,
                    phase_name_from_relative_time=None,
                    phase_assignment_agreement=None,
                    ocr_enabled=enable_ocr,
                    ocr_crop_xywh=",".join(map(str, crop_xywh)) if crop_xywh else None,
                    timing_note="frame_unreadable",
                )
            )
            continue

        sampling_rows.append(
            VideoSamplingLogRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                sample_index=int(sample_index),
                target_relative_time_sec=round(float(target_sec), 6),
                target_frame_index=int(target_frame_index),
                actual_frame_index=actual_frame_index,
                frame_readable=True,
                read_error=None,
            )
        )

        raw_ocr, parsed_overlay = try_ocr_timecode(frame, crop_xywh, enable_ocr, pytesseract_module)
        parse_success = parsed_overlay is not None

        if first_overlay_ts is None and parsed_overlay is not None:
            first_overlay_ts = parsed_overlay
            monotonic_so_far = True

        if previous_overlay_ts is not None and parsed_overlay is not None:
            monotonic_so_far = bool(monotonic_so_far) and parsed_overlay >= previous_overlay_ts
        elif monotonic_so_far is None and parsed_overlay is not None:
            monotonic_so_far = True

        if parsed_overlay is not None:
            previous_overlay_ts = parsed_overlay

        expected_from_first = None
        drift_sec = None
        if first_overlay_ts is not None:
            expected_from_first = first_overlay_ts + pd.Timedelta(seconds=float(target_sec))
            if parsed_overlay is not None:
                drift_sec = safe_float((parsed_overlay - expected_from_first).total_seconds())

        relative_assigned_time = timeline_start + pd.Timedelta(seconds=float(target_sec)) if timeline_start is not None else None
        rel_phase_order, rel_phase_name, rel_phase_type = assign_phase_by_time(relative_assigned_time, session_phases)
        overlay_phase_order, overlay_phase_name, overlay_phase_type = assign_phase_by_time(parsed_overlay, session_phases)

        if parse_success and overlay_phase_order is not None:
            assigned_time = parsed_overlay
            phase_order, phase_name, phase_type = overlay_phase_order, overlay_phase_name, overlay_phase_type
            timestamp_model = "parsed_frame_overlay_timecode"
        else:
            assigned_time = relative_assigned_time
            phase_order, phase_name, phase_type = rel_phase_order, rel_phase_name, rel_phase_type
            timestamp_model = "relative_time_assuming_video_start_equals_timeline_start"

        phase_agreement = None
        if parse_success and overlay_phase_order is not None and rel_phase_order is not None:
            phase_agreement = bool(overlay_phase_order == rel_phase_order)

        timing_note = "overlay_parsed" if parse_success else ("ocr_enabled_parse_failed" if enable_ocr else "ocr_not_enabled_relative_time_used")

        timecode_rows.append(
            VideoTimecodeQCRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                sample_index=int(sample_index),
                frame_index=actual_frame_index,
                video_relative_time_sec=round(float(target_sec), 6),
                overlay_timecode_raw=raw_ocr,
                overlay_timecode_parsed_local=iso_or_none(parsed_overlay),
                overlay_timecode_parse_success=parse_success,
                expected_time_from_first_overlay_local=iso_or_none(expected_from_first),
                timecode_drift_sec=drift_sec,
                overlay_timecode_monotonic_so_far=monotonic_so_far,
                phase_order_from_overlay=overlay_phase_order,
                phase_name_from_overlay=overlay_phase_name,
                phase_order_from_relative_time=rel_phase_order,
                phase_name_from_relative_time=rel_phase_name,
                phase_assignment_agreement=phase_agreement,
                ocr_enabled=enable_ocr,
                ocr_crop_xywh=",".join(map(str, crop_xywh)) if crop_xywh else None,
                timing_note=timing_note,
            )
        )

        features, gray = compute_frame_qc_features(frame, prev_gray, resize_width)
        prev_gray = gray

        if phase_order is None:
            frame_qc_flag = QC_WARNING
            frame_qc_reason = "frame_readable_but_not_assigned_to_phase"
        else:
            frame_qc_flag = QC_PASS
            frame_qc_reason = "frame_qc_features_computed"

        sample_feature_rows.append(
            VideoSampleQCFeatureRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                sample_index=int(sample_index),
                frame_index=actual_frame_index,
                video_relative_time_sec=round(float(target_sec), 6),
                timestamp_model=timestamp_model,
                assigned_time_local=iso_or_none(assigned_time),
                phase_order=phase_order,
                phase_name=phase_name,
                phase_type=phase_type,
                frame_readable=True,
                frame_width_processed=features["frame_width_processed"],
                frame_height_processed=features["frame_height_processed"],
                brightness_mean=features["brightness_mean"],
                brightness_sd=features["brightness_sd"],
                blur_laplacian_var=features["blur_laplacian_var"],
                motion_absdiff_mean=features["motion_absdiff_mean"],
                timecode_parse_success=parse_success,
                qc_flag=frame_qc_flag,
                qc_reason=frame_qc_reason,
            )
        )

    cap.release()

    n_targets = len(target_times)
    n_attempted = len(sampling_rows)
    n_readable = sum(1 for r in sampling_rows if r.frame_readable)
    read_success_pct = round((n_readable / n_attempted) * 100.0, 6) if n_attempted else 0.0
    parse_success_count = sum(1 for r in timecode_rows if r.overlay_timecode_parse_success)
    parse_success_pct = round((parse_success_count / n_readable) * 100.0, 6) if n_readable else None

    drift_values = [abs(r.timecode_drift_sec) for r in timecode_rows if r.timecode_drift_sec is not None]
    median_abs_drift = safe_float(np.median(drift_values)) if drift_values else None
    max_abs_drift = safe_float(np.max(drift_values)) if drift_values else None

    agreement_values = [r.phase_assignment_agreement for r in timecode_rows if r.phase_assignment_agreement is not None]
    agreement_pct = round(float(np.mean(agreement_values) * 100.0), 6) if agreement_values else None

    if enable_ocr and parse_success_pct is not None and parse_success_pct >= 80.0 and (monotonic_so_far is True):
        timing_model = "parsed_frame_overlay_timecode"
    elif enable_ocr and parse_success_pct is not None and parse_success_pct > 0:
        timing_model = "mixed_overlay_timecode_and_relative_time_fallback"
    else:
        timing_model = "relative_time_assuming_video_start_equals_timeline_start"

    # Session-level QC.
    reasons = []
    flags = []
    if read_success_pct >= 95:
        flags.append(QC_PASS)
    elif read_success_pct >= 80:
        flags.append(QC_WARNING)
        reasons.append(f"frame_read_success_pct_{read_success_pct}")
    else:
        flags.append(QC_FAIL)
        reasons.append(f"low_frame_read_success_pct_{read_success_pct}")

    if enable_ocr:
        if parse_success_pct is None or parse_success_pct < 50:
            flags.append(QC_WARNING)
            reasons.append(f"low_timecode_parse_success_pct_{parse_success_pct}")
        elif monotonic_so_far is False:
            flags.append(QC_WARNING)
            reasons.append("overlay_timecode_non_monotonic")
        else:
            flags.append(QC_PASS)
    else:
        flags.append(QC_WARNING)
        reasons.append("ocr_not_enabled_relative_timing_used")

    qc_flag = max(flags, key=lambda f: {QC_PASS: 0, QC_WARNING: 1, QC_LOW_CONFIDENCE: 2, QC_EXCLUDE: 3, QC_FAIL: 4}.get(f, 4))
    qc_reason = ";".join(reasons) if reasons else "video_qc_pass"

    qc = VideoQCRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        file_exists=file_exists,
        readable=True,
        fps=safe_float(fps),
        frame_count=safe_int(frame_count),
        duration_sec=safe_float(duration_sec),
        width=safe_int(width),
        height=safe_int(height),
        n_sample_targets=int(n_targets),
        n_frames_attempted=int(n_attempted),
        n_frames_readable=int(n_readable),
        frame_read_success_pct=read_success_pct,
        ocr_enabled=enable_ocr,
        timecode_parse_success_pct=parse_success_pct,
        timecode_monotonic=monotonic_so_far,
        median_abs_timecode_drift_sec=median_abs_drift,
        max_abs_timecode_drift_sec=max_abs_drift,
        phase_assignment_agreement_pct=agreement_pct,
        video_timing_model=timing_model,
        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )

    # Phase coverage and phase QC features.
    sample_df = pd.DataFrame([asdict(r) for r in sample_feature_rows])
    for _, phase in session_phases.iterrows():
        phase_order = int(phase["phase_order"])
        start_ts = parse_timestamp_local(phase["start_time_local"])
        end_ts = parse_timestamp_local(phase["end_time_local"])
        duration_sec_phase = float((end_ts - start_ts).total_seconds()) if start_ts is not None and end_ts is not None else float("nan")
        duration_min = duration_sec_phase / 60.0 if np.isfinite(duration_sec_phase) else float("nan")
        expected_phase_samples = expected_sample_count_for_interval(duration_sec_phase, sample_every_sec) if np.isfinite(duration_sec_phase) else 0

        if sample_df.empty:
            sub = pd.DataFrame()
        else:
            sub = sample_df[sample_df["phase_order"] == phase_order].copy()

        n_sampled = int(len(sub))
        n_readable_phase = int(sub["frame_readable"].sum()) if not sub.empty else 0
        n_timecode_parsed = int(sub["timecode_parse_success"].sum()) if not sub.empty else 0
        frame_coverage_pct = round((n_sampled / expected_phase_samples) * 100.0, 6) if expected_phase_samples else 0.0
        frame_coverage_pct = min(100.0, frame_coverage_pct)
        readable_pct = round((n_readable_phase / n_sampled) * 100.0, 6) if n_sampled else 0.0
        timecode_pct = round((n_timecode_parsed / n_sampled) * 100.0, 6) if n_sampled and enable_ocr else None
        cov_flag, cov_reason = coverage_flag(frame_coverage_pct)
        if readable_pct < 80.0:
            cov_flag = max([cov_flag, QC_WARNING], key=lambda f: {QC_PASS: 0, QC_WARNING: 1, QC_LOW_CONFIDENCE: 2, QC_EXCLUDE: 3, QC_FAIL: 4}.get(f, 4))
            cov_reason += ";low_readable_frame_pct"

        phase_cov_rows.append(
            VideoPhaseCoverageRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                phase_order=phase_order,
                phase_name=str(phase["phase_name"]),
                phase_type=str(phase["phase_type"]),
                start_time_local=str(phase["start_time_local"]),
                end_time_local=str(phase["end_time_local"]),
                duration_sec=round(duration_sec_phase, 6),
                sample_every_sec=sample_every_sec,
                expected_sampled_frames=int(expected_phase_samples),
                n_sampled_frames=n_sampled,
                n_readable_frames=n_readable_phase,
                n_timecode_parsed_frames=n_timecode_parsed,
                frame_coverage_pct=frame_coverage_pct,
                readable_frame_pct=readable_pct,
                timecode_parse_pct=timecode_pct,
                timing_model_used=timing_model,
                qc_flag=cov_flag,
                qc_reason=cov_reason,
            )
        )

        def col_mean(col: str) -> float | None:
            if sub.empty or col not in sub.columns:
                return None
            v = pd.to_numeric(sub[col], errors="coerce").dropna()
            return safe_float(v.mean()) if len(v) else None

        phase_feature_rows.append(
            VideoPhaseQCFeatureRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                phase_order=phase_order,
                phase_name=str(phase["phase_name"]),
                phase_type=str(phase["phase_type"]),
                start_time_local=str(phase["start_time_local"]),
                end_time_local=str(phase["end_time_local"]),
                duration_min=round(duration_min, 6),
                video_sampled_frames_n=n_sampled,
                video_readable_frames_n=n_readable_phase,
                video_frame_coverage_pct=frame_coverage_pct,
                video_readable_frame_pct=readable_pct,
                video_timecode_parse_pct=timecode_pct,
                video_brightness_mean=col_mean("brightness_mean"),
                video_brightness_sd=col_mean("brightness_sd"),
                video_blur_laplacian_var_mean=col_mean("blur_laplacian_var"),
                video_motion_absdiff_mean=col_mean("motion_absdiff_mean"),
                video_timing_model=timing_model,
                video_qc_flag=cov_flag,
                video_qc_reason=cov_reason,
            )
        )

    return inventory, qc, sampling_rows, timecode_rows, sample_feature_rows, phase_cov_rows, phase_feature_rows


def validate_outputs(
    metadata_df: pd.DataFrame,
    inventory_rows: list[VideoInventoryRow],
    qc_rows: list[VideoQCRow],
    sampling_rows: list[VideoSamplingLogRow],
    timecode_rows: list[VideoTimecodeQCRow],
    sample_feature_rows: list[VideoSampleQCFeatureRow],
    phase_cov_rows: list[VideoPhaseCoverageRow],
    phase_feature_rows: list[VideoPhaseQCFeatureRow],
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    expected_sessions = int(metadata_df["session_id"].nunique())
    expected_inventory = expected_sessions
    expected_qc = expected_sessions
    expected_phase_rows = expected_sessions * 8

    if len(inventory_rows) != expected_inventory:
        errors.append(f"Expected {expected_inventory} inventory rows, found {len(inventory_rows)}.")
    if len(qc_rows) != expected_qc:
        errors.append(f"Expected {expected_qc} QC rows, found {len(qc_rows)}.")
    if len(phase_cov_rows) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} phase coverage rows, found {len(phase_cov_rows)}.")
    if len(phase_feature_rows) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} phase feature rows, found {len(phase_feature_rows)}.")

    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])
    phase_cov_df = pd.DataFrame([asdict(r) for r in phase_cov_rows])

    if not qc_df.empty:
        n_fail = int((qc_df["qc_flag"] == QC_FAIL).sum())
        n_warn = int((qc_df["qc_flag"] == QC_WARNING).sum())
        n_pass = int((qc_df["qc_flag"] == QC_PASS).sum())
        if n_fail > 0:
            warnings.append(f"{n_fail} videos failed video QC.")
        if n_warn > 0:
            warnings.append(f"{n_warn} videos have warning-level video QC.")
    else:
        n_fail = n_warn = n_pass = 0

    if not phase_cov_df.empty:
        low_cov = int(phase_cov_df["qc_flag"].isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]).sum())
        if low_cov > 0:
            warnings.append(f"{low_cov} video phase coverage rows are low/excluded/failed.")

    return {
        "script": "06a_run_video_qc.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_inventory_rows": expected_inventory,
        "expected_qc_rows": expected_qc,
        "expected_phase_rows": expected_phase_rows,
        "n_inventory_rows": len(inventory_rows),
        "n_qc_rows": len(qc_rows),
        "n_sampling_log_rows": len(sampling_rows),
        "n_timecode_qc_rows": len(timecode_rows),
        "n_sample_qc_feature_rows": len(sample_feature_rows),
        "n_phase_coverage_rows": len(phase_cov_rows),
        "n_phase_qc_feature_rows": len(phase_feature_rows),
        "n_video_qc_pass": n_pass,
        "n_video_qc_warning": n_warn,
        "n_video_qc_fail": n_fail,
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(
    inventory_rows: list[VideoInventoryRow],
    qc_rows: list[VideoQCRow],
    phase_cov_rows: list[VideoPhaseCoverageRow],
    outputs: Path,
) -> None:
    import matplotlib.pyplot as plt

    inv = pd.DataFrame([asdict(r) for r in inventory_rows])
    qc = pd.DataFrame([asdict(r) for r in qc_rows])
    cov = pd.DataFrame([asdict(r) for r in phase_cov_rows])

    if not inv.empty and "duration_min" in inv.columns:
        plot_df = inv.dropna(subset=["duration_min"]).copy()
        if not plot_df.empty:
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.bar(plot_df["session_id"], plot_df["duration_min"])
            ax.set_title("Video Duration by Session")
            ax.set_xlabel("Session")
            ax.set_ylabel("Duration (min)")
            ax.tick_params(axis="x", rotation=90, labelsize=7)
            fig.tight_layout()
            path = outputs / "figures_svg" / "video" / "fig_video_duration_by_session.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format="svg")
            plt.close(fig)

    if not qc.empty and "timecode_parse_success_pct" in qc.columns:
        plot_df = qc.copy()
        if plot_df["timecode_parse_success_pct"].notna().any():
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.bar(plot_df["session_id"], plot_df["timecode_parse_success_pct"].fillna(0))
            ax.set_title("Video Overlay Timecode Parse Success by Session")
            ax.set_xlabel("Session")
            ax.set_ylabel("Parse success (%)")
            ax.tick_params(axis="x", rotation=90, labelsize=7)
            fig.tight_layout()
            path = outputs / "figures_svg" / "video" / "fig_video_timecode_parse_rate.svg"
            fig.savefig(path, format="svg")
            plt.close(fig)

    if not cov.empty:
        pivot = cov.pivot_table(index="session_id", columns="phase_order", values="frame_coverage_pct", aggfunc="first")
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(10, 7))
            im = ax.imshow(pivot.values, aspect="auto")
            ax.set_title("Video Phase Frame Coverage")
            ax.set_xlabel("Phase order")
            ax.set_ylabel("Session")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=7)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Frame coverage (%)")
            fig.tight_layout()
            path = outputs / "figures_svg" / "video" / "fig_video_phase_coverage.svg"
            fig.savefig(path, format="svg")
            plt.close(fig)


def create_report_fragment(validation_report: dict[str, Any], qc_rows: list[VideoQCRow], outputs: Path) -> None:
    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])
    if qc_df.empty:
        table_html = "<p>No video QC rows generated.</p>"
    else:
        cols = [
            "session_id",
            "light_condition",
            "time_cluster",
            "readable",
            "fps",
            "frame_count",
            "duration_sec",
            "width",
            "height",
            "n_frames_readable",
            "frame_read_success_pct",
            "ocr_enabled",
            "timecode_parse_success_pct",
            "video_timing_model",
            "qc_flag",
            "qc_reason",
        ]
        table_html = qc_df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"
    html = f"""
<section id="video-qc">
  <h2>Video QC and Timing Validation</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Inventory rows:</strong> {validation_report["n_inventory_rows"]}</p>
  <p><strong>Video QC pass:</strong> {validation_report["n_video_qc_pass"]}</p>
  <p><strong>Video QC warning:</strong> {validation_report["n_video_qc_warning"]}</p>
  <p><strong>Video QC fail:</strong> {validation_report["n_video_qc_fail"]}</p>
  <p><strong>Sampling log rows:</strong> {validation_report["n_sampling_log_rows"]}</p>
  <p><strong>Timecode QC rows:</strong> {validation_report["n_timecode_qc_rows"]}</p>
  <p><strong>Phase coverage rows:</strong> {validation_report["n_phase_coverage_rows"]}</p>

  <h3>Session-Level Video QC</h3>
  {table_html}
</section>
""".strip()
    path = outputs / "report_fragments" / "video_qc_fragment.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, validation_report: dict[str, Any]) -> None:
    manifest_path = outputs / "logs" / "pipeline_run_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    else:
        manifest = {}

    manifest.setdefault("project", "NEUROSYNC")
    manifest.setdefault("runs", [])
    manifest["runs"].append(
        {
            "script": "06a_run_video_qc.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "video_inventory": "outputs/inventory/video_inventory.csv",
                "video_qc_matrix": "outputs/qc/video/video_qc_matrix.csv",
                "video_timecode_qc": "outputs/qc/video/video_timecode_qc.csv",
                "video_frame_sampling_log": "outputs/qc/video/video_frame_sampling_log.csv",
                "video_phase_coverage": "outputs/qc/video/video_phase_coverage.csv",
                "video_sample_qc_features": "outputs/matrices/video/video_sample_qc_features.csv",
                "video_phase_qc_features": "outputs/matrices/video/video_phase_qc_features.csv",
                "video_qc_validation_report": "outputs/validation/video_qc_validation_report.json",
                "video_qc_report_fragment": "outputs/report_fragments/video_qc_fragment.html",
            },
        }
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NEUROSYNC video QC and timecode validation pipeline.")
    parser.add_argument("--sessions", type=Path, default=Path("dataset/sessions"), help="Path to session folders.")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"), help="Path to outputs directory.")
    parser.add_argument("--metadata-matrix", type=Path, default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"))
    parser.add_argument("--timeline-matrix", type=Path, default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"))
    parser.add_argument("--sample-every-sec", type=float, default=5.0, help="Sparse frame sampling interval in seconds.")
    parser.add_argument("--max-frames-per-video", type=int, default=2000, help="Safety cap on sampled frames per video. Use 0 for no cap.")
    parser.add_argument("--resize-width", type=int, default=320, help="Resize sampled frames to this width for lightweight QC features.")
    parser.add_argument("--enable-ocr", action="store_true", help="Enable OCR parsing of top-left timestamp overlay.")
    parser.add_argument("--timecode-crop", type=str, default="0,0,430,90", help="Top-left timestamp crop as x,y,w,h.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sessions_root = args.sessions.resolve()
    outputs = args.outputs.resolve()
    metadata_matrix = args.metadata_matrix.resolve()
    timeline_matrix = args.timeline_matrix.resolve()

    if not sessions_root.exists():
        print(f"ERROR: sessions directory does not exist: {sessions_root}", file=sys.stderr)
        return 2
    if not metadata_matrix.exists():
        print(f"ERROR: metadata matrix does not exist: {metadata_matrix}", file=sys.stderr)
        return 2
    if not timeline_matrix.exists():
        print(f"ERROR: timeline matrix does not exist: {timeline_matrix}", file=sys.stderr)
        return 2
    if args.sample_every_sec <= 0:
        print("ERROR: --sample-every-sec must be > 0", file=sys.stderr)
        return 2

    ensure_dirs(outputs)
    metadata_df = pd.read_csv(metadata_matrix)
    timeline_df = pd.read_csv(timeline_matrix)

    required_meta = {"session_id", "participant_id", "light_condition", "time_cluster"}
    required_timeline = {"session_id", "phase_order", "phase_name", "phase_type", "start_time_local", "end_time_local"}
    missing_meta = required_meta.difference(metadata_df.columns)
    missing_timeline = required_timeline.difference(timeline_df.columns)
    if missing_meta:
        print(f"ERROR: metadata matrix missing columns: {sorted(missing_meta)}", file=sys.stderr)
        return 2
    if missing_timeline:
        print(f"ERROR: timeline matrix missing columns: {sorted(missing_timeline)}", file=sys.stderr)
        return 2

    crop_xywh = parse_crop(args.timecode_crop) if args.timecode_crop else None
    max_frames = None if args.max_frames_per_video == 0 else args.max_frames_per_video

    try:
        pytesseract_module = maybe_import_pytesseract(args.enable_ocr)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    warnings: list[WarningRow] = []
    inventory_rows: list[VideoInventoryRow] = []
    qc_rows: list[VideoQCRow] = []
    sampling_rows_all: list[VideoSamplingLogRow] = []
    timecode_rows_all: list[VideoTimecodeQCRow] = []
    sample_feature_rows_all: list[VideoSampleQCFeatureRow] = []
    phase_cov_rows_all: list[VideoPhaseCoverageRow] = []
    phase_feature_rows_all: list[VideoPhaseQCFeatureRow] = []

    for _, meta in metadata_df.sort_values("session_id").iterrows():
        (
            inventory,
            qc,
            sampling_rows,
            timecode_rows,
            sample_feature_rows,
            phase_cov_rows,
            phase_feature_rows,
        ) = sample_video_session(
            meta=meta,
            sessions_root=sessions_root,
            timeline_df=timeline_df,
            sample_every_sec=args.sample_every_sec,
            max_frames_per_video=max_frames,
            resize_width=args.resize_width,
            enable_ocr=args.enable_ocr,
            crop_xywh=crop_xywh,
            pytesseract_module=pytesseract_module,
            warnings=warnings,
        )
        inventory_rows.append(inventory)
        qc_rows.append(qc)
        sampling_rows_all.extend(sampling_rows)
        timecode_rows_all.extend(timecode_rows)
        sample_feature_rows_all.extend(sample_feature_rows)
        phase_cov_rows_all.extend(phase_cov_rows)
        phase_feature_rows_all.extend(phase_feature_rows)

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        inventory_rows=inventory_rows,
        qc_rows=qc_rows,
        sampling_rows=sampling_rows_all,
        timecode_rows=timecode_rows_all,
        sample_feature_rows=sample_feature_rows_all,
        phase_cov_rows=phase_cov_rows_all,
        phase_feature_rows=phase_feature_rows_all,
    )

    paths = {
        "inventory": outputs / "inventory" / "video_inventory.csv",
        "qc": outputs / "qc" / "video" / "video_qc_matrix.csv",
        "timecode": outputs / "qc" / "video" / "video_timecode_qc.csv",
        "sampling": outputs / "qc" / "video" / "video_frame_sampling_log.csv",
        "coverage": outputs / "qc" / "video" / "video_phase_coverage.csv",
        "sample_features": outputs / "matrices" / "video" / "video_sample_qc_features.csv",
        "phase_features": outputs / "matrices" / "video" / "video_phase_qc_features.csv",
        "validation": outputs / "validation" / "video_qc_validation_report.json",
    }

    write_csv_dataclass(paths["inventory"], inventory_rows)
    write_csv_dataclass(paths["qc"], qc_rows)
    write_csv_dataclass(paths["timecode"], timecode_rows_all)
    write_csv_dataclass(paths["sampling"], sampling_rows_all)
    write_csv_dataclass(paths["coverage"], phase_cov_rows_all)
    write_csv_dataclass(paths["sample_features"], sample_feature_rows_all)
    write_csv_dataclass(paths["phase_features"], phase_feature_rows_all)
    paths["validation"].write_text(json.dumps(validation_report, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(inventory_rows, qc_rows, phase_cov_rows_all, outputs)
    create_report_fragment(validation_report, qc_rows, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC video QC pipeline completed.")
    print(f"Inventory rows: {validation_report['n_inventory_rows']}")
    print(f"QC rows: {validation_report['n_qc_rows']}")
    print(f"Sampling log rows: {validation_report['n_sampling_log_rows']}")
    print(f"Timecode QC rows: {validation_report['n_timecode_qc_rows']}")
    print(f"Sample QC feature rows: {validation_report['n_sample_qc_feature_rows']}")
    print(f"Phase coverage rows: {validation_report['n_phase_coverage_rows']}")
    print(f"Phase QC feature rows: {validation_report['n_phase_qc_feature_rows']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    for p in paths.values():
        print(f"  - {p}")
    print(f"  - {outputs / 'figures_svg/video/fig_video_duration_by_session.svg'}")
    print(f"  - {outputs / 'figures_svg/video/fig_video_timecode_parse_rate.svg'}")
    print(f"  - {outputs / 'figures_svg/video/fig_video_phase_coverage.svg'}")
    print(f"  - {outputs / 'report_fragments/video_qc_fragment.html'}")

    if validation_report["validation_warnings"]:
        print("\nValidation warnings:")
        for w in validation_report["validation_warnings"]:
            print(f"  - {w}")

    if not validation_report["validation_passed"]:
        print("\nValidation errors:")
        for e in validation_report["validation_errors"]:
            print(f"  - {e}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
