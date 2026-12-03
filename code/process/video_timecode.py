#!/usr/bin/env python3
"""
NEUROSYNC processing step video_timecode: video QC, timecode parsing and phase coverage

Purpose
-------
Validate large NEUROSYNC video files locally and prepare scientifically defensible
phase segmentation for later behavior/facial/gesture extraction.

This script is intentionally QC-first. It does NOT perform face/pose/gesture
recognition. That belongs to the video_behavior step (code/process/video_behavior.py) and must use the validated
sampling/timecode outputs from this script.

Important dataset-specific rule
-------------------------------
NEUROSYNC videos were recorded using OBS Studio with a VLC time-mark extension.
The visible frame overlay timestamp is top-left and has format:

    dd/mm/yyyy hh:mm:ss

Because video was not hardware-synchronized and may have been recorded with extra
pre/post experiment time, valid phase segmentation MUST use parsed frame-visible
timecode, not video-relative frame index alone.

Therefore:
- Metadata-only video QC can run without OCR.
- Final phase segmentation and downstream 06b behavior analysis require OCR/timecode.
- If timecode parsing fails or parse quality is too low, the video is marked
  not_valid_for_phase_analysis.

Default behavior
----------------
By default, this script requires timecode for valid phase analysis.
Use --metadata-only to run a preliminary non-OCR inventory/readability pass.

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

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step video_timecode
Direct call (here `outputs` is a working folder):
python code/process/video_timecode.py \
  --sessions data/dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv \
  --sample-every-sec 5 \
  --enable-ocr \
  --require-timecode \
  --timecode-crop 0,0,430,90

Required packages
-----------------
pip install opencv-python pandas numpy matplotlib tqdm

For OCR:
brew install tesseract
pip install pytesseract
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
from tqdm import tqdm


LOCAL_TIMEZONE = "Europe/Rome"
DEFAULT_VIDEO_FILENAME = "session_video.mkv"

QC_PASS = "pass"
QC_WARNING = "warning"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

VALID_QC_FLAGS = {
    QC_PASS,
    QC_WARNING,
    "corrected",
    QC_LOW_CONFIDENCE,
    QC_EXCLUDE,
    QC_FAIL,
}

OUTPUT_COLUMN_RENAMES = {
    "sampled_frame_number": "frame_n",
    "video_relative_time_sec": "video_time_sec",
    "frame_readable": "frame_ok",
    "overlay_timecode_raw": "ocr_raw",
    "overlay_timecode_cleaned": "ocr_timecode",
    "overlay_timecode_parsed_local": "frame_time_local",
    "overlay_timecode_parse_success": "timecode_ok",
    "assigned_phase_order": "phase_order",
    "assigned_phase_name": "phase_name",
    "assigned_phase_type": "phase_type",
    "phase_assignment_source": "phase_source",
    "brightness_sd": "brightness_sd",
    "blur_laplacian_var": "blur_score",
    "motion_diff_from_previous_sample": "motion_score",
    "frame_width_processed": "frame_width",
    "frame_height_processed": "frame_height",
    "n_expected_samples": "planned_qc_frame_count",
    "n_sampled_frames": "qc_frame_count",
    "n_readable_frames": "readable_qc_frame_count",
    "n_timecode_valid_frames": "timecoded_qc_frame_count",
    "video_sampled_frames_n": "qc_frame_count",
    "video_readable_frames_n": "readable_qc_frame_count",
    "video_timecode_valid_frames_n": "timecoded_qc_frame_count",
    "video_time_overlap_sec": "video_overlap_sec",
    "video_time_overlap_pct": "video_overlap_pct",
    "video_frame_coverage_pct": "video_coverage_pct",
    "frame_coverage_pct": "video_coverage_pct",
    "video_timecode_valid_pct": "valid_timecode_pct",
    "timecode_valid_pct": "valid_timecode_pct",
    "video_brightness_mean": "brightness_mean",
    "video_brightness_sd": "brightness_sd",
    "video_blur_laplacian_var_mean": "blur_mean",
    "video_blur_laplacian_var_sd": "blur_sd",
    "video_motion_proxy_mean": "motion_mean",
    "video_motion_proxy_sd": "motion_sd",
    "video_timing_model": "timing_model",
    "valid_for_phase_analysis": "phase_analysis_ok",
    "valid_for_behavior_analysis": "behavior_analysis_ok",
    "timecode_parse_rate_pct": "timecode_parse_pct",
    "timecode_monotonicity_pass": "timecode_order_ok",
    "n_timecode_parse_success": "parsed_timecode_count",
    "n_monotonicity_violations": "timecode_order_error_count",
    "first_parsed_time_local": "first_video_time",
    "last_parsed_time_local": "last_video_time",
    "parsed_video_duration_min": "parsed_span_min",
    "cv2_video_duration_min": "file_duration_min",
    "duration_difference_min": "duration_diff_min",
    "n_phase_coverage_pass": "phase_pass_count",
    "n_phase_coverage_warning": "phase_warning_count",
    "n_phase_coverage_low_confidence": "phase_low_conf_count",
    "n_phase_coverage_excluded": "phase_excluded_count",
    "n_phase_coverage_fail": "phase_fail_count",
    "target_sample_count": "planned_qc_frame_count",
    "actual_sample_count": "qc_frame_count",
    "readable_sample_count": "readable_qc_frame_count",
    "failed_sample_count": "failed_qc_frame_count",
    "save_frame_images": "save_frame_images_ok",
    "frame_readable": "frame_ok",
    "file_exists": "file_found",
    "readable": "video_readable",
    "ocr_enabled": "ocr_enabled_ok",
    "require_timecode": "timecode_required_ok",
    "metadata_only": "metadata_only_ok",
    "tesseract_available": "tesseract_found",
}

TIMECODE_PARSE_THRESHOLDS = {
    QC_PASS: 90.0,
    QC_WARNING: 75.0,
    QC_LOW_CONFIDENCE: 50.0,
}

PHASE_COVERAGE_THRESHOLDS = {
    QC_PASS: 80.0,
    QC_WARNING: 60.0,
    QC_LOW_CONFIDENCE: 50.0,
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
    fourcc: str | None
    read_status: str


@dataclass
class VideoSampleQCFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str

    sampled_frame_number: int
    video_relative_time_sec: float
    frame_readable: bool

    overlay_timecode_raw: str | None
    overlay_timecode_cleaned: str | None
    overlay_timecode_parsed_local: str | None
    overlay_timecode_parse_success: bool

    assigned_phase_order: int | None
    assigned_phase_name: str | None
    assigned_phase_type: str | None
    phase_assignment_source: str

    brightness_mean: float | None
    brightness_sd: float | None
    blur_laplacian_var: float | None
    motion_diff_from_previous_sample: float | None

    frame_width_processed: int | None
    frame_height_processed: int | None
    qc_flag: str
    qc_reason: str


@dataclass
class VideoFrameSamplingLogRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str
    sample_every_sec: float
    target_sample_count: int
    actual_sample_count: int
    readable_sample_count: int
    failed_sample_count: int
    max_frames_per_video: int | None
    save_frame_images: bool
    timing_model: str
    sampling_status: str


@dataclass
class VideoTimecodeQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str

    ocr_enabled: bool
    require_timecode: bool
    metadata_only: bool
    timecode_crop: str
    timecode_format: str
    tesseract_available: bool

    n_sampled_frames: int
    n_readable_frames: int
    n_timecode_parse_success: int
    timecode_parse_rate_pct: float
    n_monotonicity_violations: int
    timecode_monotonicity_pass: bool

    first_parsed_time_local: str | None
    last_parsed_time_local: str | None
    parsed_video_duration_min: float | None
    cv2_video_duration_min: float | None
    duration_difference_min: float | None

    timing_model: str
    valid_for_phase_analysis: bool
    valid_for_behavior_analysis: bool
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
    duration_min: float

    n_expected_samples: int
    n_sampled_frames: int
    n_readable_frames: int
    n_timecode_valid_frames: int
    video_time_overlap_sec: float
    video_time_overlap_pct: float
    frame_coverage_pct: float
    timecode_valid_pct: float
    phase_assignment_source: str
    valid_for_phase_analysis: bool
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
    video_timecode_valid_frames_n: int
    video_time_overlap_sec: float
    video_time_overlap_pct: float
    video_frame_coverage_pct: float
    video_timecode_valid_pct: float

    video_brightness_mean: float | None
    video_brightness_sd: float | None
    video_blur_laplacian_var_mean: float | None
    video_blur_laplacian_var_sd: float | None
    video_motion_proxy_mean: float | None
    video_motion_proxy_sd: float | None

    video_timing_model: str
    valid_for_phase_analysis: bool
    valid_for_behavior_analysis: bool
    qc_flag: str
    qc_reason: str


@dataclass
class VideoQCMatrixRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str

    file_exists: bool
    readable: bool
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    duration_min: float | None

    ocr_enabled: bool
    require_timecode: bool
    metadata_only: bool
    timecode_parse_rate_pct: float | None
    timecode_monotonicity_pass: bool | None
    valid_for_phase_analysis: bool
    valid_for_behavior_analysis: bool
    timing_model: str

    n_sampled_frames: int
    n_readable_frames: int
    n_phase_coverage_pass: int
    n_phase_coverage_warning: int
    n_phase_coverage_low_confidence: int
    n_phase_coverage_excluded: int
    n_phase_coverage_fail: int

    qc_flag: str
    qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "inventory",
        "qc/video",
        "matrices/video",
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
    raw_fieldnames = list(asdict(rows[0]).keys())
    fieldnames = [OUTPUT_COLUMN_RENAMES.get(name, name) for name in raw_fieldnames]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            raw_row = asdict(row)
            writer.writerow({
                OUTPUT_COLUMN_RENAMES.get(name, name): (
                    "yes" if value is True else "no" if value is False else value
                )
                for name, value in raw_row.items()
            })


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


def parse_crop(crop_text: str) -> tuple[int, int, int, int]:
    try:
        parts = [int(x.strip()) for x in crop_text.split(",")]
    except Exception as exc:
        raise ValueError("Crop must be formatted as x,y,w,h") from exc
    if len(parts) != 4:
        raise ValueError("Crop must contain exactly four integers: x,y,w,h")
    x, y, w, h = parts
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError("Crop values must satisfy x>=0, y>=0, w>0, h>0")
    return x, y, w, h


def parse_timecode_text(raw_text: str | None) -> tuple[str | None, pd.Timestamp | None]:
    """
    Parse OCR text expected to contain dd/mm/yyyy hh:mm:ss.
    Returns cleaned text and timezone-localized timestamp.
    """
    if raw_text is None:
        return None, None

    text = raw_text.strip()
    if not text:
        return None, None

    replacements = {
        "O": "0",
        "o": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "S": "5",
        "s": "5",
        "B": "8",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"[^0-9/:.\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Accept the common OCR variants seen in the dataset:
    # 31/12/2000 12:00:00, 31/12/200012:00:00, 31/12/2000:12:00:00.
    match = re.search(
        r"(?P<d>\d{1,2})[\/\-.](?P<m>\d{1,2})[\/\-.](?P<y>\d{4})\s*:?\s*"
        r"(?P<h>\d{1,2})[:\.](?P<mi>\d{1,2})[:\.](?P<s>\d{1,2})",
        cleaned,
    )
    if not match:
        return cleaned, None

    try:
        day = int(match.group("d"))
        month = int(match.group("m"))
        year = int(match.group("y"))
        hour = int(match.group("h"))
        minute = int(match.group("mi"))
        second = int(match.group("s"))
        if not 2020 <= year <= 2030:
            return cleaned, None
        ts = pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, second=second)
        ts = ts.tz_localize(LOCAL_TIMEZONE)
        normalized = f"{day:02d}/{month:02d}/{year:04d} {hour:02d}:{minute:02d}:{second:02d}"
    except Exception:
        return cleaned, None

    return normalized, ts


def timestamp_to_local(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    tz_pattern = re.compile(r"(Z$|[+-]\d{2}:?\d{2}$)")
    if tz_pattern.search(text):
        ts = pd.to_datetime(text, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return pd.Timestamp(ts).tz_convert(LOCAL_TIMEZONE)
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        try:
            return ts.tz_localize(LOCAL_TIMEZONE)
        except Exception:
            return None
    return ts.tz_convert(LOCAL_TIMEZONE)


def iso_or_none(ts: Any) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).isoformat()


def get_fourcc_string(cap: cv2.VideoCapture) -> str | None:
    try:
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        return "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip("\x00")
    except Exception:
        return None


def read_video_metadata(video_path: Path) -> dict[str, Any]:
    if not video_path.exists():
        return {
            "file_exists": False,
            "readable": False,
            "read_status": "missing",
            "file_size_bytes": None,
            "fps": None,
            "frame_count": None,
            "width": None,
            "height": None,
            "duration_sec": None,
            "duration_min": None,
            "fourcc": None,
        }

    file_size = video_path.stat().st_size
    if file_size == 0:
        return {
            "file_exists": True,
            "readable": False,
            "read_status": "present_empty",
            "file_size_bytes": file_size,
            "fps": None,
            "frame_count": None,
            "width": None,
            "height": None,
            "duration_sec": None,
            "duration_min": None,
            "fourcc": None,
        }

    cap = cv2.VideoCapture(str(video_path))
    opened = cap.isOpened()
    if not opened:
        cap.release()
        return {
            "file_exists": True,
            "readable": False,
            "read_status": "opencv_open_failed",
            "file_size_bytes": file_size,
            "fps": None,
            "frame_count": None,
            "width": None,
            "height": None,
            "duration_sec": None,
            "duration_min": None,
            "fourcc": None,
        }

    fps = safe_float(cap.get(cv2.CAP_PROP_FPS))
    frame_count_val = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    frame_count = int(frame_count_val) if np.isfinite(frame_count_val) and frame_count_val >= 0 else None
    width_val = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height_val = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    width = int(width_val) if np.isfinite(width_val) and width_val > 0 else None
    height = int(height_val) if np.isfinite(height_val) and height_val > 0 else None
    fourcc = get_fourcc_string(cap)
    cap.release()

    duration_sec = None
    duration_min = None
    if fps is not None and fps > 0 and frame_count is not None:
        duration_sec = frame_count / fps
        duration_min = duration_sec / 60.0

    readable = fps is not None and fps > 0 and frame_count is not None and frame_count > 0 and width and height

    return {
        "file_exists": True,
        "readable": bool(readable),
        "read_status": "readable" if readable else "metadata_incomplete",
        "file_size_bytes": file_size,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": safe_float(duration_sec) if duration_sec is not None else None,
        "duration_min": safe_float(duration_min) if duration_min is not None else None,
        "fourcc": fourcc,
    }


def resize_keep_aspect(frame: np.ndarray, target_width: int | None) -> np.ndarray:
    if target_width is None or target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def build_timecode_ocr_variants(crop_bgr: np.ndarray) -> dict[str, np.ndarray]:
    variants: dict[str, np.ndarray] = {}
    if crop_bgr is None or crop_bgr.size == 0:
        return variants

    variants["raw_bgr"] = crop_bgr
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    variants["gray_up4"] = up

    blur = cv2.GaussianBlur(up, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["otsu_up4"] = otsu
    variants["otsu_up4_inverted"] = cv2.bitwise_not(otsu)

    _, bright = cv2.threshold(up, 165, 255, cv2.THRESH_BINARY)
    kernel = np.ones((2, 2), np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=1)
    variants["bright_text_mask"] = bright
    variants["bright_text_mask_inverted"] = cv2.bitwise_not(bright)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(up)
    _, eq_th = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["clahe_otsu"] = eq_th
    variants["clahe_otsu_inverted"] = cv2.bitwise_not(eq_th)
    return variants


def ocr_timecode_from_frame(
    frame_bgr: np.ndarray,
    crop: tuple[int, int, int, int],
    pytesseract_module: Any,
) -> tuple[str | None, str | None, pd.Timestamp | None]:
    x, y, w, h = crop
    H, W = frame_bgr.shape[:2]
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x >= W or y >= H or x2 <= x or y2 <= y:
        return None, None, None
    crop_img = frame_bgr[y:y2, x:x2]
    crop_candidates = [crop_img]
    # The debug-proven crop for this dataset is 330x60. If a larger crop is
    # requested, also try that focused top-left region before giving up.
    if crop_img.shape[1] > 330 or crop_img.shape[0] > 60:
        crop_candidates.append(crop_img[: min(60, crop_img.shape[0]), : min(330, crop_img.shape[1])])
    config = "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789/:.- "
    best_raw = None
    best_cleaned = None
    best_parsed = None
    fallback_raw = None
    fallback_cleaned = None

    for candidate in crop_candidates:
        for variant_name, image in build_timecode_ocr_variants(candidate).items():
            try:
                raw = pytesseract_module.image_to_string(image, config=config)
            except Exception:
                continue
            raw = raw.strip() if raw is not None else ""
            cleaned, parsed = parse_timecode_text(raw)
            if fallback_raw is None:
                fallback_raw = raw
                fallback_cleaned = cleaned
            if parsed is not None:
                best_raw = raw
                best_cleaned = cleaned
                best_parsed = parsed
                break
        if best_parsed is not None:
            break

    return best_raw or fallback_raw, best_cleaned or fallback_cleaned, best_parsed


def assign_phase_by_time(
    timeline_df: pd.DataFrame,
    session_id: str,
    ts: pd.Timestamp | None,
) -> tuple[int | None, str | None, str | None]:
    if ts is None or pd.isna(ts):
        return None, None, None
    session_phases = timeline_df[timeline_df["session_id"] == session_id]
    for _, phase in session_phases.iterrows():
        start = timestamp_to_local(phase["start_time_local"])
        end = timestamp_to_local(phase["end_time_local"])
        if start is None or end is None:
            continue
        if start <= ts < end:
            return int(phase["phase_order"]), str(phase["phase_name"]), str(phase["phase_type"])
    return None, None, None


def session_timeline_bounds(
    timeline_df: pd.DataFrame,
    session_id: str,
    min_phase_order: int | None = None,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    session_phases = timeline_df[timeline_df["session_id"] == session_id]
    if min_phase_order is not None:
        session_phases = session_phases[pd.to_numeric(session_phases["phase_order"], errors="coerce") >= min_phase_order]
    starts = []
    ends = []
    for _, phase in session_phases.iterrows():
        start = timestamp_to_local(phase["start_time_local"])
        end = timestamp_to_local(phase["end_time_local"])
        if start is not None:
            starts.append(start)
        if end is not None:
            ends.append(end)
    return (min(starts) if starts else None, max(ends) if ends else None)


def session_timeline_dates(timeline_df: pd.DataFrame, session_id: str) -> set[Any]:
    dates = set()
    session_phases = timeline_df[timeline_df["session_id"] == session_id]
    for _, phase in session_phases.iterrows():
        for col in ["start_time_local", "end_time_local"]:
            ts = timestamp_to_local(phase[col])
            if ts is not None:
                dates.add(ts.date())
    return dates


def outside_timeline_reason(
    ts: pd.Timestamp | None,
    timeline_start: pd.Timestamp | None,
    timeline_end: pd.Timestamp | None,
    min_phase_order: int | None = None,
) -> str:
    if ts is None or pd.isna(ts):
        return "timecode_parse_failed"
    if timeline_start is not None and ts < timeline_start:
        if min_phase_order is not None and min_phase_order > 1:
            return f"outside_analysis_pre_phase_{min_phase_order}"
        return "outside_timeline_pre_session"
    if timeline_end is not None and ts >= timeline_end:
        return "outside_timeline_post_session"
    return "timecode_parsed_but_outside_timeline_phases"


def assign_phase_by_relative_time(
    timeline_df: pd.DataFrame,
    session_id: str,
    video_relative_sec: float,
) -> tuple[int | None, str | None, str | None]:
    """
    Debug/fallback only: assumes video starts at phase-1 start.
    This is not valid for final behavior analysis in this dataset.
    """
    session_phases = timeline_df[timeline_df["session_id"] == session_id].sort_values("phase_order")
    if session_phases.empty:
        return None, None, None
    timeline_start = timestamp_to_local(session_phases.iloc[0]["start_time_local"])
    if timeline_start is None:
        return None, None, None
    debug_time = timeline_start + pd.Timedelta(seconds=float(video_relative_sec))
    return assign_phase_by_time(timeline_df, session_id, debug_time)


def phase_coverage_qc(coverage_pct: float, valid_for_phase_analysis: bool) -> tuple[str, str]:
    if not valid_for_phase_analysis:
        return QC_EXCLUDE, "timecode_not_valid_for_phase_analysis"
    if coverage_pct >= PHASE_COVERAGE_THRESHOLDS[QC_PASS]:
        return QC_PASS, "video_phase_coverage_strong"
    if coverage_pct >= PHASE_COVERAGE_THRESHOLDS[QC_WARNING]:
        return QC_WARNING, "video_phase_coverage_usable_with_warning"
    if coverage_pct >= PHASE_COVERAGE_THRESHOLDS[QC_LOW_CONFIDENCE]:
        return QC_LOW_CONFIDENCE, "video_phase_coverage_low_confidence"
    return QC_EXCLUDE, "insufficient_video_phase_coverage"


def estimate_video_time_range_from_samples(
    sample_rows: list[VideoSampleQCFeatureRow],
    video_duration_min: float | None,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """
    Estimate the continuous video overlay-time range from OCR samples.

    Phase coverage should answer "does the video file cover this phase in
    wall-clock time?", not "did our sparse QC sampling land inside this phase?".
    Each parsed sample gives an estimate of video start:
      frame_overlay_time - video_relative_time_sec
    We use the median estimate to reduce the impact of occasional OCR jitter.
    """
    if video_duration_min is None:
        return None, None

    estimates: list[pd.Timestamp] = []
    for row in sample_rows:
        if not row.overlay_timecode_parse_success or not row.overlay_timecode_parsed_local:
            continue
        try:
            parsed_ts = pd.Timestamp(row.overlay_timecode_parsed_local)
            rel_sec = float(row.video_relative_time_sec)
        except Exception:
            continue
        estimates.append(parsed_ts - pd.Timedelta(seconds=rel_sec))

    if not estimates:
        return None, None

    estimates_sorted = sorted(estimates)
    start_estimate = estimates_sorted[len(estimates_sorted) // 2]
    end_estimate = start_estimate + pd.Timedelta(minutes=float(video_duration_min))
    return start_estimate, end_estimate


def estimate_video_start_from_rows(
    rows: list[VideoSampleQCFeatureRow],
    allowed_dates: set[Any] | None = None,
) -> pd.Timestamp | None:
    estimates: list[pd.Timestamp] = []
    for row in rows:
        if not row.overlay_timecode_parse_success or not row.overlay_timecode_parsed_local:
            continue
        try:
            parsed_ts = pd.Timestamp(row.overlay_timecode_parsed_local)
        except Exception:
            continue
        if allowed_dates and parsed_ts.date() not in allowed_dates:
            continue
        estimates.append(parsed_ts - pd.Timedelta(seconds=float(row.video_relative_time_sec)))
    if not estimates:
        return None
    estimates = sorted(estimates)
    return estimates[len(estimates) // 2]


def reject_inconsistent_timecodes(
    rows: list[VideoSampleQCFeatureRow],
    timeline_df: pd.DataFrame,
    session_id: str,
    max_drift_sec: float,
) -> None:
    allowed_dates = session_timeline_dates(timeline_df, session_id)
    video_start = estimate_video_start_from_rows(rows, allowed_dates)
    for row in rows:
        if not row.overlay_timecode_parse_success or not row.overlay_timecode_parsed_local:
            continue
        try:
            parsed_ts = pd.Timestamp(row.overlay_timecode_parsed_local)
        except Exception:
            continue
        reject_reason = None
        if allowed_dates and parsed_ts.date() not in allowed_dates:
            reject_reason = "timecode_rejected_wrong_session_date"
        elif video_start is not None:
            expected_ts = video_start + pd.Timedelta(seconds=float(row.video_relative_time_sec))
            drift_sec = abs((parsed_ts - expected_ts).total_seconds())
            if drift_sec > max_drift_sec:
                reject_reason = "timecode_rejected_inconsistent_with_video_time"
        if reject_reason is None:
            continue
        row.overlay_timecode_parse_success = False
        row.overlay_timecode_parsed_local = None
        row.assigned_phase_order = None
        row.assigned_phase_name = None
        row.assigned_phase_type = None
        row.phase_assignment_source = "timecode_rejected_qc_filter"
        row.qc_flag = QC_EXCLUDE
        row.qc_reason = reject_reason


def reject_local_nonmonotonic_timecodes(
    rows: list[VideoSampleQCFeatureRow],
    max_local_backward_sec: float,
) -> int:
    """
    Remove local OCR reversals before session-level monotonicity QC.

    With dense sampling, some overlays are read as :20/:05 when the true
    seconds are :40/:45. These single-frame OCR errors should not invalidate an
    otherwise aligned session. Larger backwards jumps are treated as joined
    video segment boundaries and are ignored by the local repair pass.
    """
    rejected = 0
    previous_accepted_ts: pd.Timestamp | None = None
    for row in sorted(rows, key=lambda r: r.sampled_frame_number):
        if not row.overlay_timecode_parse_success or not row.overlay_timecode_parsed_local:
            continue
        try:
            current_ts = pd.Timestamp(row.overlay_timecode_parsed_local)
        except Exception:
            continue
        if previous_accepted_ts is None:
            previous_accepted_ts = current_ts
            continue
        backward_sec = (previous_accepted_ts - current_ts).total_seconds()
        if backward_sec <= 0:
            previous_accepted_ts = current_ts
            continue
        if backward_sec > max_local_backward_sec:
            previous_accepted_ts = current_ts
            continue

        row.overlay_timecode_parse_success = False
        row.overlay_timecode_parsed_local = None
        row.assigned_phase_order = None
        row.assigned_phase_name = None
        row.assigned_phase_type = None
        row.phase_assignment_source = "timecode_rejected_qc_filter"
        row.qc_flag = QC_EXCLUDE
        row.qc_reason = "timecode_rejected_local_nonmonotonic_ocr"
        rejected += 1
    return rejected


def overlap_seconds(
    start_a: pd.Timestamp | None,
    end_a: pd.Timestamp | None,
    start_b: pd.Timestamp | None,
    end_b: pd.Timestamp | None,
) -> float:
    if start_a is None or end_a is None or start_b is None or end_b is None:
        return 0.0
    latest_start = max(start_a, start_b)
    earliest_end = min(end_a, end_b)
    seconds = (earliest_end - latest_start).total_seconds()
    return max(0.0, float(seconds))


def timecode_qc_flag(
    parse_rate: float,
    monotonicity_pass: bool,
    require_timecode: bool,
    metadata_only: bool,
    ocr_enabled: bool,
    timeline_overlap: bool,
    n_phase_hits: int,
) -> tuple[str, str, bool]:
    if metadata_only:
        return QC_WARNING, "metadata_only_run_no_timecode_phase_validation", False
    if require_timecode and not ocr_enabled:
        return QC_FAIL, "timecode_required_but_ocr_not_enabled", False
    if require_timecode and parse_rate <= 0:
        return QC_FAIL, "timecode_required_but_no_frames_parsed", False
    if not monotonicity_pass:
        return QC_FAIL, "timecode_non_monotonic", False
    if not timeline_overlap:
        return QC_EXCLUDE, "parsed_timecode_range_does_not_overlap_timeline", False
    if n_phase_hits <= 0:
        return QC_EXCLUDE, "parsed_timecode_overlaps_timeline_but_no_sampled_phase_hits", False

    if parse_rate >= TIMECODE_PARSE_THRESHOLDS[QC_PASS]:
        return QC_PASS, "timecode_parse_rate_strong_with_timeline_phase_hits", True
    if parse_rate >= TIMECODE_PARSE_THRESHOLDS[QC_WARNING]:
        return QC_WARNING, "timecode_parse_rate_usable_with_timeline_phase_hits", True
    if parse_rate >= TIMECODE_PARSE_THRESHOLDS[QC_LOW_CONFIDENCE]:
        return QC_LOW_CONFIDENCE, "timecode_parse_rate_low_confidence_with_timeline_phase_hits", True

    return (
        QC_LOW_CONFIDENCE,
        "timecode_parse_rate_sparse_but_timeline_phase_hits_are_clean",
        True,
    )


def compute_image_qc_features(
    frame_bgr: np.ndarray,
    prev_gray_small: np.ndarray | None,
    resize_width: int,
) -> tuple[dict[str, Any], np.ndarray]:
    small = resize_keep_aspect(frame_bgr, resize_width)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    brightness_mean = safe_float(float(gray.mean()))
    brightness_sd = safe_float(float(gray.std(ddof=1))) if gray.size > 1 else 0.0
    blur_var = safe_float(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    motion_diff = None
    if prev_gray_small is not None and prev_gray_small.shape == gray.shape:
        motion_diff = safe_float(float(cv2.absdiff(gray, prev_gray_small).mean()))

    return {
        "brightness_mean": brightness_mean,
        "brightness_sd": brightness_sd,
        "blur_laplacian_var": blur_var,
        "motion_diff_from_previous_sample": motion_diff,
        "frame_width_processed": int(small.shape[1]),
        "frame_height_processed": int(small.shape[0]),
    }, gray


def sample_video_session(
    meta: pd.Series,
    video_path: Path,
    metadata: dict[str, Any],
    timeline_df: pd.DataFrame,
    args: argparse.Namespace,
    pytesseract_module: Any | None,
    warnings: list[WarningRow],
) -> tuple[list[VideoSampleQCFeatureRow], VideoFrameSamplingLogRow, VideoTimecodeQCRow]:
    session_id = str(meta["session_id"])
    participant_id = str(meta["participant_id"])
    light_condition = str(meta["light_condition"])
    time_cluster = str(meta["time_cluster"])

    if not metadata["readable"]:
        log = VideoFrameSamplingLogRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_path=str(video_path),
            sample_every_sec=float(args.sample_every_sec),
            target_sample_count=0,
            actual_sample_count=0,
            readable_sample_count=0,
            failed_sample_count=0,
            max_frames_per_video=args.max_frames_per_video,
            save_frame_images=bool(args.save_frame_images),
            timing_model="unavailable_video_unreadable",
            sampling_status="video_unreadable",
        )
        tc = VideoTimecodeQCRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_path=str(video_path),
            ocr_enabled=bool(args.enable_ocr),
            require_timecode=bool(args.require_timecode),
            metadata_only=bool(args.metadata_only),
            timecode_crop=args.timecode_crop,
            timecode_format="dd/mm/yyyy hh:mm:ss",
            tesseract_available=pytesseract_module is not None,
            n_sampled_frames=0,
            n_readable_frames=0,
            n_timecode_parse_success=0,
            timecode_parse_rate_pct=0.0,
            n_monotonicity_violations=0,
            timecode_monotonicity_pass=False,
            first_parsed_time_local=None,
            last_parsed_time_local=None,
            parsed_video_duration_min=None,
            cv2_video_duration_min=metadata.get("duration_min"),
            duration_difference_min=None,
            timing_model="unavailable_video_unreadable",
            valid_for_phase_analysis=False,
            valid_for_behavior_analysis=False,
            qc_flag=QC_FAIL,
            qc_reason="video_unreadable",
        )
        return [], log, tc

    fps = float(metadata["fps"])
    frame_count = int(metadata["frame_count"])
    duration_sec = float(metadata["duration_sec"])
    sample_every_sec = float(args.sample_every_sec)
    step_frames = max(1, int(round(fps * sample_every_sec)))
    frame_indices = list(range(0, frame_count, step_frames))

    if args.max_frames_per_video is not None and args.max_frames_per_video > 0:
        frame_indices = frame_indices[: int(args.max_frames_per_video)]

    target_sample_count = len(frame_indices)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video became unreadable during sampling: {video_path}")

    crop = parse_crop(args.timecode_crop)
    rows: list[VideoSampleQCFeatureRow] = []
    prev_gray_small = None
    parsed_times: list[pd.Timestamp] = []
    failed_samples = 0
    analysis_start_phase_order = int(args.analysis_start_phase_order)
    timeline_start, timeline_end = session_timeline_bounds(
        timeline_df,
        session_id,
        min_phase_order=analysis_start_phase_order,
    )

    def make_sample_row(frame_idx: int) -> VideoSampleQCFeatureRow:
        nonlocal failed_samples, prev_gray_small
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        video_relative_sec = frame_idx / fps if fps > 0 else float("nan")

        if not ok or frame is None:
            failed_samples += 1
            rel_phase = assign_phase_by_relative_time(timeline_df, session_id, video_relative_sec)
            return VideoSampleQCFeatureRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                file_path=str(video_path),
                sampled_frame_number=int(frame_idx),
                video_relative_time_sec=round(float(video_relative_sec), 6),
                frame_readable=False,
                overlay_timecode_raw=None,
                overlay_timecode_cleaned=None,
                overlay_timecode_parsed_local=None,
                overlay_timecode_parse_success=False,
                assigned_phase_order=rel_phase[0] if args.metadata_only else None,
                assigned_phase_name=rel_phase[1] if args.metadata_only else None,
                assigned_phase_type=rel_phase[2] if args.metadata_only else None,
                phase_assignment_source="relative_time_debug_only" if args.metadata_only else "unassigned_timecode_missing",
                brightness_mean=None,
                brightness_sd=None,
                blur_laplacian_var=None,
                motion_diff_from_previous_sample=None,
                frame_width_processed=None,
                frame_height_processed=None,
                qc_flag=QC_FAIL,
                qc_reason="frame_read_failed",
            )

        features, gray_small = compute_image_qc_features(frame, prev_gray_small, int(args.resize_width_qc))
        prev_gray_small = gray_small

        raw_ocr = None
        cleaned_ocr = None
        parsed_ts = None
        if args.enable_ocr and pytesseract_module is not None and not args.metadata_only:
            raw_ocr, cleaned_ocr, parsed_ts = ocr_timecode_from_frame(frame, crop, pytesseract_module)
            if parsed_ts is not None:
                parsed_times.append(parsed_ts)

        if parsed_ts is not None:
            phase = assign_phase_by_time(timeline_df, session_id, parsed_ts)
            phase_source = "parsed_frame_overlay_timecode"
        elif args.metadata_only:
            phase = assign_phase_by_relative_time(timeline_df, session_id, video_relative_sec)
            phase_source = "relative_time_debug_only"
        else:
            phase = (None, None, None)
            phase_source = "unassigned_timecode_missing"

        if args.enable_ocr and not args.metadata_only:
            if parsed_ts is None:
                qc_flag = QC_EXCLUDE if args.require_timecode else QC_WARNING
                qc_reason = "timecode_parse_failed"
            elif phase[0] is None:
                qc_flag = QC_WARNING
                qc_reason = outside_timeline_reason(
                    parsed_ts,
                    timeline_start,
                    timeline_end,
                    min_phase_order=analysis_start_phase_order,
                )
            elif phase[0] < analysis_start_phase_order:
                qc_flag = QC_EXCLUDE
                qc_reason = f"phase_before_analysis_start_phase_{analysis_start_phase_order}"
            else:
                qc_flag = QC_PASS
                qc_reason = "frame_qc_valid_timecode_parsed"
        elif args.metadata_only:
            qc_flag = QC_WARNING
            qc_reason = "metadata_only_relative_phase_assignment_not_valid_final"
        else:
            qc_flag = QC_FAIL if args.require_timecode else QC_WARNING
            qc_reason = "ocr_disabled_timecode_required" if args.require_timecode else "ocr_disabled_metadata_qc_only"

        return VideoSampleQCFeatureRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_path=str(video_path),
            sampled_frame_number=int(frame_idx),
            video_relative_time_sec=round(float(video_relative_sec), 6),
            frame_readable=True,
            overlay_timecode_raw=raw_ocr,
            overlay_timecode_cleaned=cleaned_ocr,
            overlay_timecode_parsed_local=iso_or_none(parsed_ts),
            overlay_timecode_parse_success=parsed_ts is not None,
            assigned_phase_order=phase[0],
            assigned_phase_name=phase[1],
            assigned_phase_type=phase[2],
            phase_assignment_source=phase_source,
            brightness_mean=features["brightness_mean"],
            brightness_sd=features["brightness_sd"],
            blur_laplacian_var=features["blur_laplacian_var"],
            motion_diff_from_previous_sample=features["motion_diff_from_previous_sample"],
            frame_width_processed=features["frame_width_processed"],
            frame_height_processed=features["frame_height_processed"],
            qc_flag=qc_flag,
            qc_reason=qc_reason,
        )

    iterator = tqdm(frame_indices, desc=f"Video QC {session_id}", leave=False)
    for frame_idx in iterator:
        rows.append(make_sample_row(int(frame_idx)))

    video_start_estimate, video_end_estimate = estimate_video_time_range_from_samples(rows, metadata.get("duration_min"))
    sampled_frame_numbers = {r.sampled_frame_number for r in rows}
    if video_start_estimate is not None and video_end_estimate is not None and not args.metadata_only:
        session_phases = timeline_df[timeline_df["session_id"] == session_id].sort_values("phase_order")
        for _, phase in session_phases.iterrows():
            phase_order = int(phase["phase_order"])
            if phase_order < analysis_start_phase_order:
                continue
            if any(r.assigned_phase_order == phase_order and r.overlay_timecode_parse_success for r in rows):
                continue
            phase_start = timestamp_to_local(phase["start_time_local"])
            phase_end = timestamp_to_local(phase["end_time_local"])
            ov_sec = overlap_seconds(video_start_estimate, video_end_estimate, phase_start, phase_end)
            if ov_sec <= 0 or phase_start is None or phase_end is None:
                continue
            overlap_start = max(video_start_estimate, phase_start)
            overlap_end = min(video_end_estimate, phase_end)
            target_ts = overlap_start + (overlap_end - overlap_start) / 2
            target_rel_sec = (target_ts - video_start_estimate).total_seconds()
            if target_rel_sec < 0:
                continue
            target_frame = int(round(target_rel_sec * fps))
            target_frame = min(max(0, target_frame), frame_count - 1)
            if target_frame in sampled_frame_numbers:
                continue
            rows.append(make_sample_row(target_frame))
            sampled_frame_numbers.add(target_frame)

    cap.release()
    rows.sort(key=lambda r: r.sampled_frame_number)
    reject_inconsistent_timecodes(
        rows,
        timeline_df,
        session_id,
        max_drift_sec=float(args.timecode_max_drift_sec),
    )
    reject_local_nonmonotonic_timecodes(
        rows,
        max_local_backward_sec=float(args.timecode_local_backward_repair_sec),
    )

    n_sampled = len(rows)
    n_readable = sum(r.frame_readable for r in rows)
    n_parsed = sum(r.overlay_timecode_parse_success for r in rows)
    n_phase_hits = sum(
        r.frame_readable
        and r.overlay_timecode_parse_success
        and r.assigned_phase_order is not None
        and int(r.assigned_phase_order) >= analysis_start_phase_order
        for r in rows
    )
    parse_rate = round(float((n_parsed / n_readable) * 100.0), 6) if n_readable > 0 else 0.0

    monotonic_violations = 0
    sorted_rows = [r for r in rows if r.overlay_timecode_parse_success and r.overlay_timecode_parsed_local]
    parsed_series = [pd.Timestamp(r.overlay_timecode_parsed_local) for r in sorted_rows]
    for prev, curr in zip(parsed_series[:-1], parsed_series[1:]):
        backward_sec = (prev - curr).total_seconds()
        if backward_sec > float(args.timecode_join_reset_min_sec):
            continue
        if curr < prev:
            monotonic_violations += 1
    monotonic_pass = monotonic_violations == 0 and (n_parsed > 0 if args.require_timecode and not args.metadata_only else True)

    first_parsed = min(parsed_series) if parsed_series else None
    last_parsed = max(parsed_series) if parsed_series else None
    parsed_duration_min = None
    duration_diff = None
    if first_parsed is not None and last_parsed is not None:
        parsed_duration_min = float((last_parsed - first_parsed).total_seconds() / 60.0)
        if metadata.get("duration_min") is not None:
            duration_diff = parsed_duration_min - float(metadata["duration_min"])
    timeline_overlap = (
        first_parsed is not None
        and last_parsed is not None
        and timeline_start is not None
        and timeline_end is not None
        and not (last_parsed < timeline_start or first_parsed >= timeline_end)
    )

    tc_flag, tc_reason, valid_phase = timecode_qc_flag(
        parse_rate=parse_rate,
        monotonicity_pass=monotonic_pass,
        require_timecode=bool(args.require_timecode),
        metadata_only=bool(args.metadata_only),
        ocr_enabled=bool(args.enable_ocr),
        timeline_overlap=bool(timeline_overlap),
        n_phase_hits=int(n_phase_hits),
    )

    if args.metadata_only:
        timing_model = "relative_time_debug_only_metadata_qc"
    elif valid_phase:
        timing_model = "parsed_frame_overlay_timecode"
    elif args.enable_ocr:
        timing_model = "timecode_attempted_but_not_valid_for_phase_analysis"
    else:
        timing_model = "ocr_disabled_timecode_unavailable"

    log = VideoFrameSamplingLogRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        file_path=str(video_path),
        sample_every_sec=sample_every_sec,
        target_sample_count=target_sample_count,
        actual_sample_count=n_sampled,
        readable_sample_count=n_readable,
        failed_sample_count=failed_samples,
        max_frames_per_video=args.max_frames_per_video,
        save_frame_images=bool(args.save_frame_images),
        timing_model=timing_model,
        sampling_status="sampled" if n_sampled > 0 else "no_samples",
    )

    tc = VideoTimecodeQCRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        file_path=str(video_path),
        ocr_enabled=bool(args.enable_ocr),
        require_timecode=bool(args.require_timecode),
        metadata_only=bool(args.metadata_only),
        timecode_crop=args.timecode_crop,
        timecode_format="dd/mm/yyyy hh:mm:ss",
        tesseract_available=pytesseract_module is not None,
        n_sampled_frames=n_sampled,
        n_readable_frames=n_readable,
        n_timecode_parse_success=n_parsed,
        timecode_parse_rate_pct=parse_rate,
        n_monotonicity_violations=monotonic_violations,
        timecode_monotonicity_pass=bool(monotonic_pass),
        first_parsed_time_local=iso_or_none(first_parsed),
        last_parsed_time_local=iso_or_none(last_parsed),
        parsed_video_duration_min=safe_float(parsed_duration_min) if parsed_duration_min is not None else None,
        cv2_video_duration_min=metadata.get("duration_min"),
        duration_difference_min=safe_float(duration_diff) if duration_diff is not None else None,
        timing_model=timing_model,
        valid_for_phase_analysis=bool(valid_phase),
        valid_for_behavior_analysis=bool(valid_phase),
        qc_flag=tc_flag,
        qc_reason=tc_reason,
    )

    return rows, log, tc


def build_phase_outputs_for_session(
    meta: pd.Series,
    timeline_df: pd.DataFrame,
    sample_rows: list[VideoSampleQCFeatureRow],
    timecode_qc: VideoTimecodeQCRow,
    sample_every_sec: float,
    analysis_start_phase_order: int,
) -> tuple[list[VideoPhaseCoverageRow], list[VideoPhaseQCFeatureRow]]:
    session_id = str(meta["session_id"])
    participant_id = str(meta["participant_id"])
    light_condition = str(meta["light_condition"])
    time_cluster = str(meta["time_cluster"])

    samples_df = pd.DataFrame([asdict(r) for r in sample_rows])
    phases = timeline_df[timeline_df["session_id"] == session_id].sort_values("phase_order")
    video_start_estimate, video_end_estimate = estimate_video_time_range_from_samples(
        sample_rows,
        timecode_qc.cv2_video_duration_min,
    )

    cov_rows: list[VideoPhaseCoverageRow] = []
    feat_rows: list[VideoPhaseQCFeatureRow] = []

    for _, phase in phases.iterrows():
        phase_order = int(phase["phase_order"])
        phase_is_in_analysis_window = phase_order >= int(analysis_start_phase_order)
        duration_min = float(phase["duration_min"])
        duration_sec = duration_min * 60.0
        expected_samples = max(1, int(math.floor(duration_sec / sample_every_sec))) if sample_every_sec > 0 else 0
        phase_start = timestamp_to_local(phase["start_time_local"])
        phase_end = timestamp_to_local(phase["end_time_local"])
        temporal_overlap_sec = overlap_seconds(
            video_start_estimate,
            video_end_estimate,
            phase_start,
            phase_end,
        )

        if samples_df.empty:
            phase_samples = pd.DataFrame()
        else:
            phase_samples = samples_df[samples_df["assigned_phase_order"] == phase_order].copy()

        n_sampled = int(len(phase_samples))
        n_readable = int(phase_samples["frame_readable"].sum()) if not phase_samples.empty else 0
        n_tc_valid = int(phase_samples["overlay_timecode_parse_success"].sum()) if not phase_samples.empty else 0

        if timecode_qc.valid_for_phase_analysis and phase_is_in_analysis_window:
            coverage_numerator_sec = temporal_overlap_sec
            phase_source = "parsed_frame_overlay_timecode"
        else:
            coverage_numerator_sec = 0.0
            phase_source = (
                f"phase_before_analysis_start_phase_{analysis_start_phase_order}"
                if not phase_is_in_analysis_window
                else timecode_qc.timing_model
            )

        frame_cov_pct = (
            round(float(min(100.0, (coverage_numerator_sec / duration_sec) * 100.0)), 6)
            if duration_sec > 0
            else 0.0
        )
        tc_valid_pct = round(float((n_tc_valid / n_readable) * 100.0), 6) if n_readable > 0 else 0.0
        if not phase_is_in_analysis_window:
            qc_flag, qc_reason = QC_EXCLUDE, f"phase_before_analysis_start_phase_{analysis_start_phase_order}"
        else:
            qc_flag, qc_reason = phase_coverage_qc(frame_cov_pct, timecode_qc.valid_for_phase_analysis)

        cov_rows.append(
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
                duration_min=duration_min,
                n_expected_samples=expected_samples,
                n_sampled_frames=n_sampled,
                n_readable_frames=n_readable,
                n_timecode_valid_frames=n_tc_valid,
                video_time_overlap_sec=round(float(temporal_overlap_sec), 6),
                video_time_overlap_pct=frame_cov_pct,
                frame_coverage_pct=frame_cov_pct,
                timecode_valid_pct=tc_valid_pct,
                phase_assignment_source=phase_source,
                valid_for_phase_analysis=bool(timecode_qc.valid_for_phase_analysis),
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

        valid_features = phase_samples.copy()
        if timecode_qc.valid_for_phase_analysis and phase_is_in_analysis_window and not valid_features.empty:
            valid_features = valid_features[
                valid_features["overlay_timecode_parse_success"]
                & valid_features["frame_readable"]
            ]
        else:
            valid_features = valid_features.iloc[0:0]

        def mean_or_none(col: str) -> float | None:
            if valid_features.empty or col not in valid_features.columns:
                return None
            return safe_float(pd.to_numeric(valid_features[col], errors="coerce").mean())

        def sd_or_none(col: str) -> float | None:
            if valid_features.empty or col not in valid_features.columns:
                return None
            vals = pd.to_numeric(valid_features[col], errors="coerce").dropna()
            if len(vals) <= 1:
                return 0.0 if len(vals) == 1 else None
            return safe_float(vals.std(ddof=1))

        feat_rows.append(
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
                duration_min=duration_min,
                video_sampled_frames_n=n_sampled,
                video_readable_frames_n=n_readable,
                video_timecode_valid_frames_n=n_tc_valid,
                video_time_overlap_sec=round(float(temporal_overlap_sec), 6),
                video_time_overlap_pct=frame_cov_pct,
                video_frame_coverage_pct=frame_cov_pct,
                video_timecode_valid_pct=tc_valid_pct,
                video_brightness_mean=mean_or_none("brightness_mean"),
                video_brightness_sd=sd_or_none("brightness_mean"),
                video_blur_laplacian_var_mean=mean_or_none("blur_laplacian_var"),
                video_blur_laplacian_var_sd=sd_or_none("blur_laplacian_var"),
                video_motion_proxy_mean=mean_or_none("motion_diff_from_previous_sample"),
                video_motion_proxy_sd=sd_or_none("motion_diff_from_previous_sample"),
                video_timing_model=timecode_qc.timing_model,
                valid_for_phase_analysis=bool(timecode_qc.valid_for_phase_analysis),
                valid_for_behavior_analysis=bool(timecode_qc.valid_for_behavior_analysis),
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    return cov_rows, feat_rows


def build_video_qc_matrix_row(
    meta: pd.Series,
    inventory: VideoInventoryRow,
    sample_log: VideoFrameSamplingLogRow,
    timecode_qc: VideoTimecodeQCRow,
    phase_cov_rows: list[VideoPhaseCoverageRow],
) -> VideoQCMatrixRow:
    analysis_phase_cov_rows = [
        r for r in phase_cov_rows
        if not str(r.qc_reason).startswith("phase_before_analysis_start_phase_")
    ]
    flags = [r.qc_flag for r in phase_cov_rows]
    analysis_flags = [r.qc_flag for r in analysis_phase_cov_rows]
    counts = {flag: flags.count(flag) for flag in [QC_PASS, QC_WARNING, QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]}

    severity = {QC_PASS: 0, QC_WARNING: 1, QC_LOW_CONFIDENCE: 2, QC_EXCLUDE: 3, QC_FAIL: 4}
    combined_flags = [timecode_qc.qc_flag]
    if not inventory.readable:
        combined_flags.append(QC_FAIL)
    if analysis_flags:
        combined_flags.extend(analysis_flags)
    qc_flag = max(combined_flags, key=lambda f: severity.get(f, 4))

    reasons = []
    if not inventory.readable:
        reasons.append(inventory.read_status)
    reasons.append(timecode_qc.qc_reason)
    if (
        analysis_flags.count(QC_EXCLUDE)
        or analysis_flags.count(QC_FAIL)
        or analysis_flags.count(QC_LOW_CONFIDENCE)
    ):
        reasons.append("one_or_more_phase_coverage_rows_low_excluded_or_failed")

    return VideoQCMatrixRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        file_path=inventory.file_path,
        file_exists=inventory.file_exists,
        readable=inventory.readable,
        fps=inventory.fps,
        frame_count=inventory.frame_count,
        width=inventory.width,
        height=inventory.height,
        duration_min=inventory.duration_min,
        ocr_enabled=timecode_qc.ocr_enabled,
        require_timecode=timecode_qc.require_timecode,
        metadata_only=timecode_qc.metadata_only,
        timecode_parse_rate_pct=timecode_qc.timecode_parse_rate_pct,
        timecode_monotonicity_pass=timecode_qc.timecode_monotonicity_pass,
        valid_for_phase_analysis=timecode_qc.valid_for_phase_analysis,
        valid_for_behavior_analysis=timecode_qc.valid_for_behavior_analysis,
        timing_model=timecode_qc.timing_model,
        n_sampled_frames=sample_log.actual_sample_count,
        n_readable_frames=sample_log.readable_sample_count,
        n_phase_coverage_pass=counts[QC_PASS],
        n_phase_coverage_warning=counts[QC_WARNING],
        n_phase_coverage_low_confidence=counts[QC_LOW_CONFIDENCE],
        n_phase_coverage_excluded=counts[QC_EXCLUDE],
        n_phase_coverage_fail=counts[QC_FAIL],
        qc_flag=qc_flag,
        qc_reason=";".join(sorted(set(reasons))),
    )


def process_all_sessions(
    sessions_root: Path,
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    args: argparse.Namespace,
    pytesseract_module: Any | None,
    warnings: list[WarningRow],
) -> tuple[
    list[VideoInventoryRow],
    list[VideoQCMatrixRow],
    list[VideoTimecodeQCRow],
    list[VideoFrameSamplingLogRow],
    list[VideoPhaseCoverageRow],
    list[VideoSampleQCFeatureRow],
    list[VideoPhaseQCFeatureRow],
]:
    inventory_rows: list[VideoInventoryRow] = []
    qc_rows: list[VideoQCMatrixRow] = []
    timecode_rows: list[VideoTimecodeQCRow] = []
    sampling_logs: list[VideoFrameSamplingLogRow] = []
    phase_cov_rows_all: list[VideoPhaseCoverageRow] = []
    sample_feature_rows_all: list[VideoSampleQCFeatureRow] = []
    phase_feature_rows_all: list[VideoPhaseQCFeatureRow] = []

    for _, meta in metadata_df.sort_values("session_id").iterrows():
        session_id = str(meta["session_id"])
        video_path = sessions_root / session_id / "video" / args.video_filename
        metadata = read_video_metadata(video_path)

        inv = VideoInventoryRow(
            session_id=session_id,
            participant_id=str(meta["participant_id"]),
            light_condition=str(meta["light_condition"]),
            time_cluster=str(meta["time_cluster"]),
            file_path=str(video_path),
            file_exists=bool(metadata["file_exists"]),
            file_size_bytes=metadata["file_size_bytes"],
            readable=bool(metadata["readable"]),
            fps=metadata["fps"],
            frame_count=metadata["frame_count"],
            width=metadata["width"],
            height=metadata["height"],
            duration_sec=metadata["duration_sec"],
            duration_min=metadata["duration_min"],
            fourcc=metadata["fourcc"],
            read_status=str(metadata["read_status"]),
        )
        inventory_rows.append(inv)

        if not inv.file_exists:
            warnings.append(WarningRow(utc_now_iso(), "warning", "video_missing", session_id, str(video_path), "Video file missing."))
        elif not inv.readable:
            warnings.append(WarningRow(utc_now_iso(), "warning", "video_unreadable_or_incomplete", session_id, str(video_path), inv.read_status))

        sample_rows, sample_log, timecode_qc = sample_video_session(
            meta=meta,
            video_path=video_path,
            metadata=metadata,
            timeline_df=timeline_df,
            args=args,
            pytesseract_module=pytesseract_module,
            warnings=warnings,
        )
        sample_feature_rows_all.extend(sample_rows)
        sampling_logs.append(sample_log)
        timecode_rows.append(timecode_qc)

        phase_cov_rows, phase_feature_rows = build_phase_outputs_for_session(
            meta=meta,
            timeline_df=timeline_df,
            sample_rows=sample_rows,
            timecode_qc=timecode_qc,
            sample_every_sec=float(args.sample_every_sec),
            analysis_start_phase_order=int(args.analysis_start_phase_order),
        )
        phase_cov_rows_all.extend(phase_cov_rows)
        phase_feature_rows_all.extend(phase_feature_rows)

        qc_rows.append(build_video_qc_matrix_row(meta, inv, sample_log, timecode_qc, phase_cov_rows))

    return (
        inventory_rows,
        qc_rows,
        timecode_rows,
        sampling_logs,
        phase_cov_rows_all,
        sample_feature_rows_all,
        phase_feature_rows_all,
    )


def validate_outputs(
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    inventory_rows: list[VideoInventoryRow],
    qc_rows: list[VideoQCMatrixRow],
    timecode_rows: list[VideoTimecodeQCRow],
    sampling_logs: list[VideoFrameSamplingLogRow],
    phase_cov_rows: list[VideoPhaseCoverageRow],
    sample_rows: list[VideoSampleQCFeatureRow],
    phase_feature_rows: list[VideoPhaseQCFeatureRow],
    args: argparse.Namespace,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    expected_sessions = int(metadata_df["session_id"].nunique())
    expected_phase_rows = int(timeline_df[["session_id", "phase_order"]].drop_duplicates().shape[0])

    if len(inventory_rows) != expected_sessions:
        errors.append(f"Expected {expected_sessions} video inventory rows, found {len(inventory_rows)}.")
    if len(qc_rows) != expected_sessions:
        errors.append(f"Expected {expected_sessions} video QC rows, found {len(qc_rows)}.")
    if len(timecode_rows) != expected_sessions:
        errors.append(f"Expected {expected_sessions} video timecode QC rows, found {len(timecode_rows)}.")
    if len(sampling_logs) != expected_sessions:
        errors.append(f"Expected {expected_sessions} video sampling log rows, found {len(sampling_logs)}.")
    if len(phase_cov_rows) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} video phase coverage rows, found {len(phase_cov_rows)}.")
    if len(phase_feature_rows) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} video phase feature rows, found {len(phase_feature_rows)}.")

    inv_df = pd.DataFrame([asdict(r) for r in inventory_rows])
    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])
    tc_df = pd.DataFrame([asdict(r) for r in timecode_rows])
    cov_df = pd.DataFrame([asdict(r) for r in phase_cov_rows])

    n_readable = int(inv_df["readable"].sum()) if not inv_df.empty else 0
    n_valid_phase = int(tc_df["valid_for_phase_analysis"].sum()) if not tc_df.empty else 0
    n_valid_behavior = int(tc_df["valid_for_behavior_analysis"].sum()) if not tc_df.empty else 0
    readable_session_ids = set(inv_df.loc[inv_df["readable"], "session_id"]) if not inv_df.empty else set()
    readable_tc_df = tc_df[tc_df["session_id"].isin(readable_session_ids)] if not tc_df.empty else tc_df
    n_readable_valid_phase = int(readable_tc_df["valid_for_phase_analysis"].sum()) if not readable_tc_df.empty else 0
    n_readable_valid_behavior = int(readable_tc_df["valid_for_behavior_analysis"].sum()) if not readable_tc_df.empty else 0

    if not inv_df.empty and n_readable < expected_sessions:
        warnings.append(f"{expected_sessions - n_readable} videos are missing/unreadable.")

    if args.require_timecode and not args.metadata_only:
        if n_readable_valid_phase < n_readable:
            warnings.append(f"{n_readable - n_readable_valid_phase} readable videos are not valid for phase analysis based on timecode QC.")
        if n_readable_valid_behavior < n_readable:
            warnings.append(f"{n_readable - n_readable_valid_behavior} readable videos are not valid for downstream 06b behavior analysis.")

    if not cov_df.empty:
        analysis_cov_df = cov_df[
            ~cov_df["qc_reason"].astype(str).str.startswith("phase_before_analysis_start_phase_")
        ]
        low_cov = int(analysis_cov_df["qc_flag"].isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]).sum())
        if low_cov > 0:
            warnings.append(f"{low_cov} video phase coverage rows are low/excluded/failed.")

    if not qc_df.empty:
        n_fail = int((qc_df["qc_flag"] == QC_FAIL).sum())
        if n_fail > 0 and args.require_timecode and not args.metadata_only:
            # Not an output schema failure; QC failure is data quality evidence.
            warnings.append(f"{n_fail} sessions have fail-level video QC.")

    return {
        "script": "code/process/video_timecode.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_phase_coverage_rows": expected_phase_rows,
        "n_inventory_rows": len(inventory_rows),
        "n_video_qc_rows": len(qc_rows),
        "n_timecode_qc_rows": len(timecode_rows),
        "n_frame_sampling_log_rows": len(sampling_logs),
        "n_sample_qc_feature_rows": len(sample_rows),
        "n_phase_coverage_rows": len(phase_cov_rows),
        "n_phase_qc_feature_rows": len(phase_feature_rows),
        "n_videos_readable": n_readable,
        "n_videos_valid_for_phase_analysis": n_valid_phase,
        "n_videos_valid_for_behavior_analysis": n_valid_behavior,
        "n_readable_videos_valid_for_phase_analysis": n_readable_valid_phase,
        "n_readable_videos_valid_for_behavior_analysis": n_readable_valid_behavior,
        "ocr_enabled": bool(args.enable_ocr),
        "require_timecode": bool(args.require_timecode),
        "metadata_only": bool(args.metadata_only),
        "sample_every_sec": float(args.sample_every_sec),
        "timecode_crop": args.timecode_crop,
        "analysis_start_phase_order": int(args.analysis_start_phase_order),
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(
    inventory_rows: list[VideoInventoryRow],
    timecode_rows: list[VideoTimecodeQCRow],
    phase_cov_rows: list[VideoPhaseCoverageRow],
    outputs: Path,
) -> None:
    import matplotlib.pyplot as plt

    inv_df = pd.DataFrame([asdict(r) for r in inventory_rows])
    tc_df = pd.DataFrame([asdict(r) for r in timecode_rows])
    cov_df = pd.DataFrame([asdict(r) for r in phase_cov_rows])

    if not inv_df.empty and "duration_min" in inv_df.columns:
        plot_df = inv_df.dropna(subset=["duration_min"]).copy()
        if not plot_df.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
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

    if not tc_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(tc_df["session_id"], tc_df["timecode_parse_rate_pct"])
        ax.axhline(90, linewidth=1)
        ax.axhline(75, linewidth=1)
        ax.axhline(50, linewidth=1)
        ax.set_title("Video Timecode OCR Parse Rate by Session")
        ax.set_xlabel("Session")
        ax.set_ylabel("Parse rate (%)")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        fig.tight_layout()
        path = outputs / "figures_svg" / "video" / "fig_video_timecode_parse_rate.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg")
        plt.close(fig)

    if not cov_df.empty:
        cov_df["frame_coverage_pct"] = pd.to_numeric(cov_df["frame_coverage_pct"], errors="coerce")
        pivot = cov_df.pivot_table(
            index="session_id",
            columns="phase_order",
            values="frame_coverage_pct",
            aggfunc="first",
        )
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(10, 7))
            im = ax.imshow(pivot.values, aspect="auto")
            ax.set_title("Video Phase Coverage from Parsed Frame Timecode")
            ax.set_xlabel("Phase order")
            ax.set_ylabel("Session")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=7)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Coverage (%)")
            fig.tight_layout()
            path = outputs / "figures_svg" / "video" / "fig_video_phase_coverage.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format="svg")
            plt.close(fig)


def create_report_fragment(
    validation_report: dict[str, Any],
    qc_rows: list[VideoQCMatrixRow],
    outputs: Path,
) -> None:
    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])
    if qc_df.empty:
        table_html = "<p>No video QC rows generated.</p>"
    else:
        cols = [
            "session_id",
            "readable",
            "duration_min",
            "timecode_parse_rate_pct",
            "timecode_monotonicity_pass",
            "valid_for_phase_analysis",
            "valid_for_behavior_analysis",
            "timing_model",
            "n_sampled_frames",
            "qc_flag",
            "qc_reason",
        ]
        table_html = qc_df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"
    html = f"""
<section id="video-qc">
  <h2>Video QC and Timecode Validation</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Readable videos:</strong> {validation_report["n_videos_readable"]} / {validation_report["expected_sessions"]}</p>
  <p><strong>Valid for phase analysis:</strong> {validation_report["n_readable_videos_valid_for_phase_analysis"]} / {validation_report["n_videos_readable"]} readable videos ({validation_report["n_videos_valid_for_phase_analysis"]} / {validation_report["expected_sessions"]} total sessions)</p>
  <p><strong>Valid for behavior analysis:</strong> {validation_report["n_readable_videos_valid_for_behavior_analysis"]} / {validation_report["n_videos_readable"]} readable videos ({validation_report["n_videos_valid_for_behavior_analysis"]} / {validation_report["expected_sessions"]} total sessions)</p>
  <p><strong>Sample interval:</strong> {validation_report["sample_every_sec"]} seconds</p>
  <p><strong>OCR enabled:</strong> {validation_report["ocr_enabled"]}</p>
  <p><strong>Timecode required:</strong> {validation_report["require_timecode"]}</p>
  <p><strong>Timecode crop:</strong> {validation_report["timecode_crop"]}</p>
  <p><strong>Sample QC feature rows:</strong> {validation_report["n_sample_qc_feature_rows"]}</p>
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
            "script": "code/process/video_timecode.py",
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


def resolve_ocr_dependency(enable_ocr: bool, metadata_only: bool, require_timecode: bool) -> Any | None:
    if metadata_only:
        return None
    if not enable_ocr:
        if require_timecode:
            raise SystemExit(
                "ERROR: --require-timecode was set but --enable-ocr was not.\n"
                "For final video phase segmentation, please install OCR dependencies and rerun:\n"
                "  brew install tesseract\n"
                "  pip install pytesseract\n"
                "Then run with --enable-ocr --require-timecode.\n"
                "For preliminary metadata-only diagnostics, use --metadata-only."
            )
        return None

    if shutil.which("tesseract") is None:
        raise SystemExit(
            "ERROR: Tesseract executable was not found, but --enable-ocr was set.\n"
            "Please install it locally:\n"
            "  brew install tesseract\n"
            "and ensure the 'tesseract' command is on PATH."
        )
    try:
        import pytesseract  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "ERROR: pytesseract is not installed, but --enable-ocr was set.\n"
            "Please install it locally:\n"
            "  pip install pytesseract"
        ) from exc
    return pytesseract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NEUROSYNC video QC and frame timecode validation."
    )
    parser.add_argument("--sessions", type=Path, default=Path("dataset/sessions"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--metadata-matrix",
        type=Path,
        default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"),
    )
    parser.add_argument(
        "--timeline-matrix",
        type=Path,
        default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"),
    )
    parser.add_argument("--video-filename", type=str, default=DEFAULT_VIDEO_FILENAME)
    parser.add_argument("--sample-every-sec", type=float, default=5.0)
    parser.add_argument("--max-frames-per-video", type=int, default=None)
    parser.add_argument("--resize-width-qc", type=int, default=320)
    parser.add_argument(
        "--analysis-start-phase-order",
        type=int,
        default=3,
        help="First timeline phase counted for video phase/behavior analysis. Default 3 to match physiological recording coverage.",
    )
    parser.add_argument(
        "--timecode-max-drift-sec",
        type=float,
        default=30.0,
        help="Reject parsed OCR timestamps that differ from the robust video-time model by more than this many seconds. Default 30.",
    )
    parser.add_argument(
        "--timecode-local-backward-repair-sec",
        type=float,
        default=90.0,
        help="Reject local OCR timestamps that move backwards by up to this many seconds. Larger backwards jumps are treated as joined-video segment boundaries. Default 90.",
    )
    parser.add_argument(
        "--timecode-join-reset-min-sec",
        type=float,
        default=90.0,
        help="Backwards jumps larger than this many seconds are treated as joined-video segment boundaries instead of monotonicity failures. Default 90.",
    )
    parser.add_argument(
        "--timecode-crop",
        type=str,
        default="0,0,430,90",
        help="Top-left timecode crop as x,y,w,h. Default expects dd/mm/yyyy hh:mm:ss overlay.",
    )
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        help="Enable OCR parsing of the visible top-left video timecode. Requires tesseract + pytesseract.",
    )
    parser.add_argument(
        "--require-timecode",
        action="store_true",
        default=True,
        help="Require valid parsed timecode for phase/behavior analysis. Default true.",
    )
    parser.add_argument(
        "--no-require-timecode",
        dest="require_timecode",
        action="store_false",
        help="Allow non-timecode diagnostic run. Not valid for final phase segmentation.",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Run only metadata/readability/relative-time diagnostic mode. Not valid for final phase segmentation.",
    )
    parser.add_argument(
        "--save-frame-images",
        action="store_true",
        help="Reserved for future debugging. Current script does not save frame images by default.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.sample_every_sec <= 0:
        print("ERROR: --sample-every-sec must be > 0", file=sys.stderr)
        return 2
    if args.analysis_start_phase_order < 1:
        print("ERROR: --analysis-start-phase-order must be >= 1", file=sys.stderr)
        return 2
    if args.timecode_max_drift_sec <= 0:
        print("ERROR: --timecode-max-drift-sec must be > 0", file=sys.stderr)
        return 2
    if args.timecode_local_backward_repair_sec <= 0:
        print("ERROR: --timecode-local-backward-repair-sec must be > 0", file=sys.stderr)
        return 2
    if args.timecode_join_reset_min_sec <= 0:
        print("ERROR: --timecode-join-reset-min-sec must be > 0", file=sys.stderr)
        return 2

    try:
        parse_crop(args.timecode_crop)
    except ValueError as exc:
        print(f"ERROR: invalid --timecode-crop: {exc}", file=sys.stderr)
        return 2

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

    ensure_dirs(outputs)

    pytesseract_module = resolve_ocr_dependency(
        enable_ocr=bool(args.enable_ocr),
        metadata_only=bool(args.metadata_only),
        require_timecode=bool(args.require_timecode),
    )

    metadata_df = pd.read_csv(metadata_matrix)
    timeline_df = pd.read_csv(timeline_matrix)

    required_meta = {"session_id", "participant_id", "light_condition", "time_cluster"}
    required_timeline = {
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
        "phase_order",
        "phase_name",
        "phase_type",
        "start_time_local",
        "end_time_local",
        "duration_min",
    }
    missing_meta = required_meta.difference(metadata_df.columns)
    missing_timeline = required_timeline.difference(timeline_df.columns)
    if missing_meta:
        print(f"ERROR: metadata matrix missing columns: {sorted(missing_meta)}", file=sys.stderr)
        return 2
    if missing_timeline:
        print(f"ERROR: timeline matrix missing columns: {sorted(missing_timeline)}", file=sys.stderr)
        return 2

    warnings: list[WarningRow] = []

    (
        inventory_rows,
        qc_rows,
        timecode_rows,
        sampling_logs,
        phase_cov_rows,
        sample_feature_rows,
        phase_feature_rows,
    ) = process_all_sessions(
        sessions_root=sessions_root,
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        args=args,
        pytesseract_module=pytesseract_module,
        warnings=warnings,
    )

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        inventory_rows=inventory_rows,
        qc_rows=qc_rows,
        timecode_rows=timecode_rows,
        sampling_logs=sampling_logs,
        phase_cov_rows=phase_cov_rows,
        sample_rows=sample_feature_rows,
        phase_feature_rows=phase_feature_rows,
        args=args,
    )

    inventory_path = outputs / "inventory" / "video_inventory.csv"
    qc_path = outputs / "qc" / "video" / "video_qc_matrix.csv"
    timecode_path = outputs / "qc" / "video" / "video_timecode_qc.csv"
    sampling_path = outputs / "qc" / "video" / "video_frame_sampling_log.csv"
    phase_coverage_path = outputs / "qc" / "video" / "video_phase_coverage.csv"
    sample_features_path = outputs / "matrices" / "video" / "video_sample_qc_features.csv"
    phase_features_path = outputs / "matrices" / "video" / "video_phase_qc_features.csv"
    validation_path = outputs / "validation" / "video_qc_validation_report.json"

    write_csv_dataclass(inventory_path, inventory_rows)
    write_csv_dataclass(qc_path, qc_rows)
    write_csv_dataclass(timecode_path, timecode_rows)
    write_csv_dataclass(sampling_path, sampling_logs)
    write_csv_dataclass(phase_coverage_path, phase_cov_rows)
    write_csv_dataclass(sample_features_path, sample_feature_rows)
    write_csv_dataclass(phase_features_path, phase_feature_rows)

    validation_path.write_text(json.dumps(validation_report, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(inventory_rows, timecode_rows, phase_cov_rows, outputs)
    create_report_fragment(validation_report, qc_rows, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC video QC/timecode pipeline completed.")
    print(f"Readable videos: {validation_report['n_videos_readable']} / {validation_report['expected_sessions']}")
    print(
        "Valid for phase analysis: "
        f"{validation_report['n_readable_videos_valid_for_phase_analysis']} / {validation_report['n_videos_readable']} readable "
        f"({validation_report['n_videos_valid_for_phase_analysis']} / {validation_report['expected_sessions']} total)"
    )
    print(
        "Valid for behavior analysis: "
        f"{validation_report['n_readable_videos_valid_for_behavior_analysis']} / {validation_report['n_videos_readable']} readable "
        f"({validation_report['n_videos_valid_for_behavior_analysis']} / {validation_report['expected_sessions']} total)"
    )
    print(f"Sample QC feature rows: {validation_report['n_sample_qc_feature_rows']}")
    print(f"Phase coverage rows: {validation_report['n_phase_coverage_rows']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    for p in [
        inventory_path,
        qc_path,
        timecode_path,
        sampling_path,
        phase_coverage_path,
        sample_features_path,
        phase_features_path,
        validation_path,
        outputs / "figures_svg/video/fig_video_duration_by_session.svg",
        outputs / "figures_svg/video/fig_video_timecode_parse_rate.svg",
        outputs / "figures_svg/video/fig_video_phase_coverage.svg",
        outputs / "report_fragments/video_qc_fragment.html",
    ]:
        print(f"  - {p}")

    if validation_report["validation_warnings"]:
        print("\nValidation warnings:")
        for warning in validation_report["validation_warnings"]:
            print(f"  - {warning}")

    if not validation_report["validation_passed"]:
        print("\nValidation errors:")
        for error in validation_report["validation_errors"]:
            print(f"  - {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
