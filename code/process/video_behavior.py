#!/usr/bin/env python3
"""
NEUROSYNC processing step video_behavior: face, pose and gesture proxy features from video

Purpose
-------
Extract scientifically defensible video-derived behavioral proxy features from
validated NEUROSYNC video frames.

This step depends on the video_timecode outputs and uses ONLY frames with valid parsed video
timecode and valid phase assignment. It does not infer psychological states as
ground truth. Outputs are model-derived visual/behavioral descriptors with
coverage and QC flags.

Primary model backend
---------------------
MediaPipe Holistic is used as the first production baseline because it provides
face, pose, and hand landmarks in a single local Python pass.

Inputs
------
dataset/sessions/<session_id>/video/session_video.mkv
outputs/qc/video/video_qc_matrix.csv
outputs/qc/video/video_timecode_qc.csv
outputs/qc/video/video_phase_coverage.csv
outputs/matrices/video/video_sample_qc_features.csv
outputs/matrices/timeline/timeline_phase_matrix.csv
outputs/matrices/metadata/session_metadata_matrix.csv

Outputs
-------
outputs/matrices/video/video_behavior_frame_features.csv
outputs/matrices/video/video_behavior_phase_features.csv
outputs/qc/video/video_behavior_model_qc.csv
outputs/validation/video_behavior_validation_report.json
outputs/figures_svg/video_behavior/fig_video_behavior_detection_coverage.svg
outputs/figures_svg/video_behavior/fig_video_behavior_phase_motion.svg
outputs/report_fragments/video_behavior_fragment.html

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step video_behavior
Direct call (here `outputs` is a working folder):
python code/process/video_behavior.py \
  --sessions data/dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv \
  --video-sample-features outputs/matrices/video/video_sample_qc_features.csv \
  --video-qc-matrix outputs/qc/video/video_qc_matrix.csv \
  --video-timecode-qc outputs/qc/video/video_timecode_qc.csv \
  --video-phase-coverage outputs/qc/video/video_phase_coverage.csv \
  --resize-width 640

Install before running
----------------------
pip install opencv-python pandas numpy matplotlib tqdm mediapipe
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


DEFAULT_VIDEO_FILENAME = "session_video.mkv"

QC_PASS = "pass"
QC_WARNING = "warning"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

FACE_LEFT_EYE = [33, 160, 158, 133, 153, 144]
FACE_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
FACE_MOUTH = [13, 14, 78, 308]
FACE_NOSE_TIP = 1

POSE_IDS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}


@dataclass
class BehaviorFrameFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str

    frame_n: int
    video_time_sec: float
    frame_time_local: str | None
    phase_order: int
    phase_name: str
    phase_type: str

    frame_ok: bool
    behavior_frame_processed: bool
    model_backend: str
    model_version: str
    resize_width: int
    frame_width_model: int | None
    frame_height_model: int | None

    face_detected: bool
    face_landmark_n: int
    face_bbox_width_norm: float | None
    face_bbox_height_norm: float | None
    face_center_x_norm: float | None
    face_center_y_norm: float | None
    face_area_norm: float | None
    mouth_openness_norm: float | None
    left_eye_openness_norm: float | None
    right_eye_openness_norm: float | None
    face_motion_proxy: float | None

    pose_detected: bool
    pose_landmark_n: int
    pose_visibility_mean: float | None
    shoulder_width_norm: float | None
    upper_body_center_x_norm: float | None
    upper_body_center_y_norm: float | None
    upper_body_motion_proxy: float | None

    left_hand_detected: bool
    right_hand_detected: bool
    hand_count: int
    left_hand_center_x_norm: float | None
    left_hand_center_y_norm: float | None
    right_hand_center_x_norm: float | None
    right_hand_center_y_norm: float | None
    left_hand_motion_proxy: float | None
    right_hand_motion_proxy: float | None
    gesture_activity_proxy: float | None

    qc_flag: str
    qc_reason: str


@dataclass
class BehaviorPhaseFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    phase_order: int
    phase_name: str
    phase_type: str

    sampled_valid_timecode_frames_n: int
    behavior_processed_frames_n: int
    behavior_processing_coverage_pct: float

    face_detected_frames_n: int
    face_presence_pct: float
    pose_detected_frames_n: int
    pose_presence_pct: float
    any_hand_detected_frames_n: int
    hand_presence_pct: float
    both_hands_detected_frames_n: int
    both_hands_presence_pct: float

    mouth_openness_mean: float | None
    mouth_openness_sd: float | None
    eye_openness_mean: float | None
    eye_openness_sd: float | None
    face_motion_mean: float | None
    face_motion_sd: float | None

    pose_visibility_mean: float | None
    shoulder_width_mean: float | None
    upper_body_motion_mean: float | None
    upper_body_motion_sd: float | None

    hand_motion_mean: float | None
    hand_motion_sd: float | None
    gesture_activity_mean: float | None
    gesture_activity_sd: float | None

    model_backend: str
    model_version: str
    qc_flag: str
    qc_reason: str


@dataclass
class BehaviorModelQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    video_phase_analysis_ok: bool
    video_qc_flag: str
    video_timecode_qc_flag: str
    input_valid_frames_n: int
    attempted_frames_n: int
    processed_frames_n: int
    processing_coverage_pct: float
    face_presence_pct: float
    pose_presence_pct: float
    hand_presence_pct: float
    model_backend: str
    model_version: str
    qc_flag: str
    qc_reason: str


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "matrices/video",
        "qc/video",
        "validation",
        "figures_svg/video_behavior",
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
            raw = asdict(row)
            writer.writerow({
                k: ("yes" if v is True else "no" if v is False else v)
                for k, v in raw.items()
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


def mean_or_none(values: pd.Series | list[Any]) -> float | None:
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(vals) == 0:
        return None
    return safe_float(vals.mean())


def sd_or_none(values: pd.Series | list[Any]) -> float | None:
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(vals) == 0:
        return None
    if len(vals) == 1:
        return 0.0
    return safe_float(vals.std(ddof=1))


def pct(n: int, d: int) -> float:
    return round(float((n / d) * 100.0), 6) if d > 0 else 0.0


class MediaPipeHolisticBackend:
    """Compatibility wrapper for MediaPipe Legacy Solutions and Tasks API.

    MediaPipe >= 0.10.31 may not expose `mp.solutions`. In that case this
    wrapper uses the current Tasks API HolisticLandmarker, which requires an
    explicit `.task` model file supplied with --mediapipe-task-model.
    """

    def __init__(self, args: argparse.Namespace):
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "ERROR: mediapipe is not installed. Please install it locally first:\n"
                "  pip install mediapipe\n"
                "Then rerun 06b."
            ) from exc

        try:
            self.version = importlib.metadata.version("mediapipe")
        except Exception:
            self.version = getattr(mp, "__version__", "unknown")

        self.mp = mp
        self.backend_requested = str(args.mediapipe_backend)
        self.backend = None
        self.instance = None
        self.task_model_path = None

        legacy_available = hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")

        if self.backend_requested in {"auto", "legacy"} and legacy_available:
            self.backend = "mediapipe_legacy_holistic"
            self.instance = mp.solutions.holistic.Holistic(
                static_image_mode=True,
                model_complexity=int(args.model_complexity),
                refine_face_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=float(args.min_detection_confidence),
                min_tracking_confidence=float(args.min_tracking_confidence),
            )
            return

        if self.backend_requested == "legacy" and not legacy_available:
            raise SystemExit(
                "ERROR: --mediapipe-backend legacy was requested, but this MediaPipe build "
                "does not expose mp.solutions.holistic. Either install a legacy-compatible "
                "MediaPipe version in a separate environment, or use --mediapipe-backend tasks "
                "with --mediapipe-task-model /path/to/holistic_landmarker.task."
            )

        # Current MediaPipe Tasks API backend. Requires a model asset bundle.
        task_model = getattr(args, "mediapipe_task_model", None)
        if task_model is None or str(task_model).strip() == "":
            raise SystemExit(
                "ERROR: Your installed MediaPipe does not expose mp.solutions.holistic, so 06b must use "
                "the MediaPipe Tasks API. Please download/provide the HolisticLandmarker .task model "
                "file locally and rerun with:\n"
                "  --mediapipe-backend tasks --mediapipe-task-model models/holistic_landmarker.task\n"
                "No model file was downloaded automatically."
            )

        task_model_path = Path(task_model).expanduser().resolve()
        if not task_model_path.exists():
            raise SystemExit(
                f"ERROR: MediaPipe task model file does not exist: {task_model_path}\n"
                "Please download/provide the HolisticLandmarker .task model file and rerun."
            )

        try:
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore
            from mediapipe.tasks.python.vision import holistic_landmarker as hl  # type: ignore
        except Exception as exc:
            raise SystemExit(
                "ERROR: MediaPipe Tasks API imports failed. Your installed mediapipe package "
                "does not support the required HolisticLandmarker Tasks API in this environment. "
                "Please check the installed mediapipe version or use a compatible environment."
            ) from exc

        options = hl.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_face_detection_confidence=float(args.min_detection_confidence),
            min_face_landmarks_confidence=float(args.min_detection_confidence),
            min_pose_detection_confidence=float(args.min_detection_confidence),
            min_pose_landmarks_confidence=float(args.min_detection_confidence),
            min_hand_landmarks_confidence=float(args.min_detection_confidence),
            output_face_blendshapes=False,
            output_segmentation_mask=False,
        )
        self.instance = hl.HolisticLandmarker.create_from_options(options)
        self.backend = "mediapipe_tasks_holistic_landmarker"
        self.task_model_path = str(task_model_path)

    @staticmethod
    def _as_legacy_landmarks(landmarks: Any) -> Any | None:
        # Tasks API returns plain lists; legacy API returns object.landmark.
        if landmarks is None:
            return None
        if hasattr(landmarks, "landmark"):
            return landmarks
        try:
            lm_list = list(landmarks)
        except Exception:
            return None
        if len(lm_list) == 0:
            return None
        return SimpleNamespace(landmark=lm_list)

    def process(self, rgb: np.ndarray) -> Any:
        if self.backend == "mediapipe_legacy_holistic":
            return self.instance.process(rgb)

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.instance.detect(image)
        return SimpleNamespace(
            face_landmarks=self._as_legacy_landmarks(getattr(result, "face_landmarks", None)),
            pose_landmarks=self._as_legacy_landmarks(getattr(result, "pose_landmarks", None)),
            left_hand_landmarks=self._as_legacy_landmarks(getattr(result, "left_hand_landmarks", None)),
            right_hand_landmarks=self._as_legacy_landmarks(getattr(result, "right_hand_landmarks", None)),
        )

    def close(self) -> None:
        if self.instance is not None and hasattr(self.instance, "close"):
            self.instance.close()


def require_mediapipe(args: argparse.Namespace) -> MediaPipeHolisticBackend:
    return MediaPipeHolisticBackend(args)


def resize_keep_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def normalized_distance(a: Any, b: Any) -> float:
    return float(math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2))


def point_xy(landmark: Any) -> tuple[float, float]:
    return float(landmark.x), float(landmark.y)


def center_of_landmarks(landmarks: list[Any]) -> tuple[float | None, float | None]:
    if not landmarks:
        return None, None
    xs = [float(lm.x) for lm in landmarks]
    ys = [float(lm.y) for lm in landmarks]
    return safe_float(np.mean(xs)), safe_float(np.mean(ys))


def bbox_from_landmarks(landmarks: list[Any]) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if not landmarks:
        return None, None, None, None, None
    xs = np.array([float(lm.x) for lm in landmarks], dtype=float)
    ys = np.array([float(lm.y) for lm in landmarks], dtype=float)
    w = float(np.nanmax(xs) - np.nanmin(xs))
    h = float(np.nanmax(ys) - np.nanmin(ys))
    cx = float((np.nanmax(xs) + np.nanmin(xs)) / 2.0)
    cy = float((np.nanmax(ys) + np.nanmin(ys)) / 2.0)
    area = w * h
    return safe_float(w), safe_float(h), safe_float(cx), safe_float(cy), safe_float(area)


def eye_openness(face_lms: list[Any], eye_idx: list[int]) -> float | None:
    try:
        p0, p1, p2, p3, p4, p5 = [face_lms[i] for i in eye_idx]
        vertical = (normalized_distance(p1, p5) + normalized_distance(p2, p4)) / 2.0
        horizontal = normalized_distance(p0, p3)
        if horizontal <= 0:
            return None
        return safe_float(vertical / horizontal)
    except Exception:
        return None


def mouth_openness(face_lms: list[Any], face_height: float | None) -> float | None:
    try:
        vertical = normalized_distance(face_lms[FACE_MOUTH[0]], face_lms[FACE_MOUTH[1]])
        if face_height is None or face_height <= 0:
            return safe_float(vertical)
        return safe_float(vertical / face_height)
    except Exception:
        return None


def pose_visibility_mean(pose_lms: list[Any]) -> float | None:
    if not pose_lms:
        return None
    vals = []
    for lm in pose_lms:
        if hasattr(lm, "visibility"):
            vals.append(float(lm.visibility))
    if not vals:
        return None
    return safe_float(np.mean(vals))


def upper_body_landmarks(pose_lms: list[Any]) -> list[Any]:
    out = []
    for key in ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]:
        idx = POSE_IDS[key]
        if idx < len(pose_lms):
            out.append(pose_lms[idx])
    return out


def shoulder_width(pose_lms: list[Any]) -> float | None:
    try:
        return safe_float(normalized_distance(pose_lms[POSE_IDS["left_shoulder"]], pose_lms[POSE_IDS["right_shoulder"]]))
    except Exception:
        return None


def motion_from_centers(prev: tuple[float | None, float | None] | None, curr: tuple[float | None, float | None]) -> float | None:
    if prev is None:
        return None
    if curr[0] is None or curr[1] is None or prev[0] is None or prev[1] is None:
        return None
    return safe_float(math.sqrt((curr[0] - prev[0]) ** 2 + (curr[1] - prev[1]) ** 2))


def get_bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([False] * len(df), index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "yes", "1"])


def normalize_06a_sample_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "sampled_frame_number": "frame_n",
        "video_relative_time_sec": "video_time_sec",
        "frame_readable": "frame_ok",
        "overlay_timecode_parsed_local": "frame_time_local",
        "overlay_timecode_parse_success": "timecode_ok",
        "assigned_phase_order": "phase_order",
        "assigned_phase_name": "phase_name",
        "assigned_phase_type": "phase_type",
        "phase_assignment_source": "phase_source",
    }
    existing = {k: v for k, v in rename.items() if k in df.columns and v not in df.columns}
    df = df.rename(columns=existing).copy()
    return df


def normalize_06a_qc_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "readable": "video_readable",
        "valid_for_phase_analysis": "phase_analysis_ok",
        "valid_for_behavior_analysis": "behavior_analysis_ok",
        "timecode_parse_rate_pct": "timecode_parse_pct",
    }
    existing = {k: v for k, v in rename.items() if k in df.columns and v not in df.columns}
    return df.rename(columns=existing).copy()


def select_valid_behavior_frames(sample_df: pd.DataFrame, analysis_start_phase_order: int) -> pd.DataFrame:
    df = normalize_06a_sample_columns(sample_df)
    required = ["session_id", "file_path", "frame_n", "video_time_sec", "frame_ok", "timecode_ok", "phase_order"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"video_sample_qc_features is missing required normalized columns: {missing}")

    frame_ok = get_bool_col(df, "frame_ok")
    timecode_ok = get_bool_col(df, "timecode_ok")
    phase_order = pd.to_numeric(df["phase_order"], errors="coerce")

    keep = frame_ok & timecode_ok & phase_order.notna() & (phase_order >= analysis_start_phase_order)

    if "qc_reason" in df.columns:
        # Prefer fully valid timecode rows. Keep phase-assigned rows even if the
        # per-frame reason is not exactly this string, because later 06a repairs
        # may mark low-confidence but valid rows differently.
        bad_reasons = {
            "timecode_parse_failed",
            "timecode_rejected_wrong_session_date",
            "timecode_rejected_inconsistent_with_video_time",
            "timecode_rejected_local_nonmonotonic_ocr",
            "outside_timeline_post_session",
        }
        keep = keep & ~df["qc_reason"].astype(str).isin(bad_reasons)

    out = df[keep].copy()
    out["phase_order"] = pd.to_numeric(out["phase_order"], errors="coerce").astype(int)
    out["frame_n"] = pd.to_numeric(out["frame_n"], errors="coerce").astype(int)
    out["video_time_sec"] = pd.to_numeric(out["video_time_sec"], errors="coerce")
    return out


def extract_frame_features_for_session(
    session_id: str,
    frames_df: pd.DataFrame,
    metadata_row: pd.Series,
    video_qc_row: pd.Series | None,
    args: argparse.Namespace,
    holistic: Any,
    model_version: str,
    warnings: list[WarningRow],
) -> tuple[list[BehaviorFrameFeatureRow], BehaviorModelQCRow]:
    participant_id = str(metadata_row["participant_id"])
    light_condition = str(metadata_row["light_condition"])
    time_cluster = str(metadata_row["time_cluster"])

    video_path = Path(str(frames_df.iloc[0]["file_path"])) if not frames_df.empty else Path("")
    if not video_path.exists():
        warnings.append(WarningRow(utc_now_iso(), "warning", "video_missing_for_behavior", session_id, str(video_path), "Video missing during 06b."))
        return [], BehaviorModelQCRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            video_phase_analysis_ok=False,
            video_qc_flag=str(video_qc_row.get("qc_flag", "unknown")) if video_qc_row is not None else "unknown",
            video_timecode_qc_flag="unknown",
            input_valid_frames_n=int(len(frames_df)),
            attempted_frames_n=0,
            processed_frames_n=0,
            processing_coverage_pct=0.0,
            face_presence_pct=0.0,
            pose_presence_pct=0.0,
            hand_presence_pct=0.0,
            model_backend="mediapipe_holistic",
            model_version=model_version,
            qc_flag=QC_FAIL,
            qc_reason="video_missing_for_behavior",
        )

    if args.behavior_every_n_valid_samples > 1:
        frames_df = frames_df.sort_values("frame_n").iloc[:: int(args.behavior_every_n_valid_samples)].copy()
    if args.max_frames_per_session is not None and args.max_frames_per_session > 0:
        frames_df = frames_df.sort_values("frame_n").head(int(args.max_frames_per_session)).copy()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        warnings.append(WarningRow(utc_now_iso(), "warning", "video_open_failed_for_behavior", session_id, str(video_path), "OpenCV could not open video during 06b."))
        return [], BehaviorModelQCRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            video_phase_analysis_ok=False,
            video_qc_flag=str(video_qc_row.get("qc_flag", "unknown")) if video_qc_row is not None else "unknown",
            video_timecode_qc_flag="unknown",
            input_valid_frames_n=int(len(frames_df)),
            attempted_frames_n=0,
            processed_frames_n=0,
            processing_coverage_pct=0.0,
            face_presence_pct=0.0,
            pose_presence_pct=0.0,
            hand_presence_pct=0.0,
            model_backend="mediapipe_holistic",
            model_version=model_version,
            qc_flag=QC_FAIL,
            qc_reason="video_open_failed_for_behavior",
        )

    rows: list[BehaviorFrameFeatureRow] = []
    prev_face_center: tuple[float | None, float | None] | None = None
    prev_upper_body_center: tuple[float | None, float | None] | None = None
    prev_left_hand_center: tuple[float | None, float | None] | None = None
    prev_right_hand_center: tuple[float | None, float | None] | None = None

    attempted = 0
    processed = 0

    iterator = tqdm(frames_df.sort_values("frame_n").itertuples(index=False), total=len(frames_df), desc=f"06b {session_id}", leave=False)
    for rec in iterator:
        frame_n = int(getattr(rec, "frame_n"))
        attempted += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_n)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            row = BehaviorFrameFeatureRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                file_path=str(video_path),
                frame_n=frame_n,
                video_time_sec=safe_float(getattr(rec, "video_time_sec")) or 0.0,
                frame_time_local=getattr(rec, "frame_time_local", None),
                phase_order=int(getattr(rec, "phase_order")),
                phase_name=str(getattr(rec, "phase_name", "")),
                phase_type=str(getattr(rec, "phase_type", "")),
                frame_ok=False,
                behavior_frame_processed=False,
                model_backend="mediapipe_holistic",
                model_version=model_version,
                resize_width=int(args.resize_width),
                frame_width_model=None,
                frame_height_model=None,
                face_detected=False,
                face_landmark_n=0,
                face_bbox_width_norm=None,
                face_bbox_height_norm=None,
                face_center_x_norm=None,
                face_center_y_norm=None,
                face_area_norm=None,
                mouth_openness_norm=None,
                left_eye_openness_norm=None,
                right_eye_openness_norm=None,
                face_motion_proxy=None,
                pose_detected=False,
                pose_landmark_n=0,
                pose_visibility_mean=None,
                shoulder_width_norm=None,
                upper_body_center_x_norm=None,
                upper_body_center_y_norm=None,
                upper_body_motion_proxy=None,
                left_hand_detected=False,
                right_hand_detected=False,
                hand_count=0,
                left_hand_center_x_norm=None,
                left_hand_center_y_norm=None,
                right_hand_center_x_norm=None,
                right_hand_center_y_norm=None,
                left_hand_motion_proxy=None,
                right_hand_motion_proxy=None,
                gesture_activity_proxy=None,
                qc_flag=QC_FAIL,
                qc_reason="frame_read_failed_in_06b",
            )
            rows.append(row)
            continue

        frame_model = resize_keep_aspect(frame_bgr, int(args.resize_width))
        rgb = cv2.cvtColor(frame_model, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = holistic.process(rgb)
        rgb.flags.writeable = True
        processed += 1

        h_model, w_model = frame_model.shape[:2]

        face_detected = result.face_landmarks is not None
        face_lms = list(result.face_landmarks.landmark) if face_detected else []
        face_n = len(face_lms)
        face_w = face_h = face_cx = face_cy = face_area = None
        mouth_open = left_eye_open = right_eye_open = face_motion = None
        if face_lms:
            face_w, face_h, face_cx, face_cy, face_area = bbox_from_landmarks(face_lms)
            mouth_open = mouth_openness(face_lms, face_h)
            left_eye_open = eye_openness(face_lms, FACE_LEFT_EYE)
            right_eye_open = eye_openness(face_lms, FACE_RIGHT_EYE)
            face_center = (face_cx, face_cy)
            face_motion = motion_from_centers(prev_face_center, face_center)
            prev_face_center = face_center
        else:
            prev_face_center = None

        pose_detected = result.pose_landmarks is not None
        pose_lms = list(result.pose_landmarks.landmark) if pose_detected else []
        pose_n = len(pose_lms)
        pose_vis = pose_visibility_mean(pose_lms) if pose_lms else None
        shoulder_w = shoulder_width(pose_lms) if pose_lms else None
        upper_center = center_of_landmarks(upper_body_landmarks(pose_lms)) if pose_lms else (None, None)
        upper_motion = motion_from_centers(prev_upper_body_center, upper_center)
        prev_upper_body_center = upper_center if pose_lms else None

        left_detected = result.left_hand_landmarks is not None
        right_detected = result.right_hand_landmarks is not None
        left_lms = list(result.left_hand_landmarks.landmark) if left_detected else []
        right_lms = list(result.right_hand_landmarks.landmark) if right_detected else []
        left_center = center_of_landmarks(left_lms) if left_lms else (None, None)
        right_center = center_of_landmarks(right_lms) if right_lms else (None, None)
        left_motion = motion_from_centers(prev_left_hand_center, left_center)
        right_motion = motion_from_centers(prev_right_hand_center, right_center)
        prev_left_hand_center = left_center if left_lms else None
        prev_right_hand_center = right_center if right_lms else None
        hand_count = int(left_detected) + int(right_detected)
        hand_motions = [x for x in [left_motion, right_motion] if x is not None]
        gesture_activity = safe_float(np.mean(hand_motions)) if hand_motions else None

        detected_any = face_detected or pose_detected or left_detected or right_detected
        qc_flag = QC_PASS if detected_any else QC_WARNING
        qc_reason = "behavior_models_detected_visual_landmarks" if detected_any else "no_face_pose_or_hand_detected"

        rows.append(BehaviorFrameFeatureRow(
            session_id=session_id,
            participant_id=participant_id,
            light_condition=light_condition,
            time_cluster=time_cluster,
            file_path=str(video_path),
            frame_n=frame_n,
            video_time_sec=safe_float(getattr(rec, "video_time_sec")) or 0.0,
            frame_time_local=getattr(rec, "frame_time_local", None),
            phase_order=int(getattr(rec, "phase_order")),
            phase_name=str(getattr(rec, "phase_name", "")),
            phase_type=str(getattr(rec, "phase_type", "")),
            frame_ok=True,
            behavior_frame_processed=True,
            model_backend="mediapipe_holistic",
            model_version=model_version,
            resize_width=int(args.resize_width),
            frame_width_model=w_model,
            frame_height_model=h_model,
            face_detected=face_detected,
            face_landmark_n=face_n,
            face_bbox_width_norm=face_w,
            face_bbox_height_norm=face_h,
            face_center_x_norm=face_cx,
            face_center_y_norm=face_cy,
            face_area_norm=face_area,
            mouth_openness_norm=mouth_open,
            left_eye_openness_norm=left_eye_open,
            right_eye_openness_norm=right_eye_open,
            face_motion_proxy=face_motion,
            pose_detected=pose_detected,
            pose_landmark_n=pose_n,
            pose_visibility_mean=pose_vis,
            shoulder_width_norm=shoulder_w,
            upper_body_center_x_norm=upper_center[0],
            upper_body_center_y_norm=upper_center[1],
            upper_body_motion_proxy=upper_motion,
            left_hand_detected=left_detected,
            right_hand_detected=right_detected,
            hand_count=hand_count,
            left_hand_center_x_norm=left_center[0],
            left_hand_center_y_norm=left_center[1],
            right_hand_center_x_norm=right_center[0],
            right_hand_center_y_norm=right_center[1],
            left_hand_motion_proxy=left_motion,
            right_hand_motion_proxy=right_motion,
            gesture_activity_proxy=gesture_activity,
            qc_flag=qc_flag,
            qc_reason=qc_reason,
        ))

    cap.release()

    attempted_frames = attempted
    processed_frames = sum(r.behavior_frame_processed for r in rows)
    face_frames = sum(r.face_detected for r in rows)
    pose_frames = sum(r.pose_detected for r in rows)
    hand_frames = sum(r.hand_count > 0 for r in rows)

    processing_cov = pct(processed_frames, attempted_frames)
    face_pct = pct(face_frames, processed_frames)
    pose_pct = pct(pose_frames, processed_frames)
    hand_pct = pct(hand_frames, processed_frames)

    if processed_frames == 0:
        qc_flag = QC_FAIL
        qc_reason = "no_behavior_frames_processed"
    elif processing_cov < 80:
        qc_flag = QC_LOW_CONFIDENCE
        qc_reason = "behavior_processing_coverage_low"
    elif face_pct < 20 and pose_pct < 20:
        qc_flag = QC_LOW_CONFIDENCE
        qc_reason = "low_face_and_pose_detection_coverage"
    elif face_pct < 50 or pose_pct < 50:
        qc_flag = QC_WARNING
        qc_reason = "moderate_face_or_pose_detection_coverage"
    else:
        qc_flag = QC_PASS
        qc_reason = "behavior_model_qc_pass"

    model_qc = BehaviorModelQCRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        video_phase_analysis_ok=str(video_qc_row.get("phase_analysis_ok", "yes")).lower() in ["yes", "true", "1"] if video_qc_row is not None else True,
        video_qc_flag=str(video_qc_row.get("qc_flag", "unknown")) if video_qc_row is not None else "unknown",
        video_timecode_qc_flag="not_joined_in_06b_input",
        input_valid_frames_n=int(len(frames_df)),
        attempted_frames_n=attempted_frames,
        processed_frames_n=processed_frames,
        processing_coverage_pct=processing_cov,
        face_presence_pct=face_pct,
        pose_presence_pct=pose_pct,
        hand_presence_pct=hand_pct,
        model_backend="mediapipe_holistic",
        model_version=model_version,
        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )

    return rows, model_qc


def aggregate_phase_features(frame_rows: list[BehaviorFrameFeatureRow]) -> list[BehaviorPhaseFeatureRow]:
    if not frame_rows:
        return []
    df = pd.DataFrame([asdict(r) for r in frame_rows])
    rows: list[BehaviorPhaseFeatureRow] = []

    group_cols = ["session_id", "participant_id", "light_condition", "time_cluster", "phase_order", "phase_name", "phase_type"]
    for key, g in df.groupby(group_cols, dropna=False):
        session_id, participant_id, light_condition, time_cluster, phase_order, phase_name, phase_type = key
        n = int(len(g))
        n_processed = int(get_bool_col(g, "behavior_frame_processed").sum())
        face_n = int(get_bool_col(g, "face_detected").sum())
        pose_n = int(get_bool_col(g, "pose_detected").sum())
        hand_n = int((pd.to_numeric(g["hand_count"], errors="coerce").fillna(0) > 0).sum())
        both_hand_n = int((pd.to_numeric(g["hand_count"], errors="coerce").fillna(0) >= 2).sum())
        eye_mean_series = pd.concat([
            pd.to_numeric(g["left_eye_openness_norm"], errors="coerce"),
            pd.to_numeric(g["right_eye_openness_norm"], errors="coerce"),
        ], ignore_index=True)
        hand_motion_series = pd.concat([
            pd.to_numeric(g["left_hand_motion_proxy"], errors="coerce"),
            pd.to_numeric(g["right_hand_motion_proxy"], errors="coerce"),
        ], ignore_index=True)

        processing_cov = pct(n_processed, n)
        face_presence = pct(face_n, n_processed)
        pose_presence = pct(pose_n, n_processed)
        hand_presence = pct(hand_n, n_processed)

        if n_processed == 0:
            qc_flag = QC_FAIL
            qc_reason = "no_behavior_frames_processed_for_phase"
        elif processing_cov < 80:
            qc_flag = QC_LOW_CONFIDENCE
            qc_reason = "phase_behavior_processing_coverage_low"
        elif face_presence < 20 and pose_presence < 20:
            qc_flag = QC_LOW_CONFIDENCE
            qc_reason = "phase_low_face_and_pose_detection"
        elif face_presence < 50 or pose_presence < 50:
            qc_flag = QC_WARNING
            qc_reason = "phase_moderate_face_or_pose_detection"
        else:
            qc_flag = QC_PASS
            qc_reason = "phase_behavior_features_usable"

        rows.append(BehaviorPhaseFeatureRow(
            session_id=str(session_id),
            participant_id=str(participant_id),
            light_condition=str(light_condition),
            time_cluster=str(time_cluster),
            phase_order=int(phase_order),
            phase_name=str(phase_name),
            phase_type=str(phase_type),
            sampled_valid_timecode_frames_n=n,
            behavior_processed_frames_n=n_processed,
            behavior_processing_coverage_pct=processing_cov,
            face_detected_frames_n=face_n,
            face_presence_pct=face_presence,
            pose_detected_frames_n=pose_n,
            pose_presence_pct=pose_presence,
            any_hand_detected_frames_n=hand_n,
            hand_presence_pct=hand_presence,
            both_hands_detected_frames_n=both_hand_n,
            both_hands_presence_pct=pct(both_hand_n, n_processed),
            mouth_openness_mean=mean_or_none(g["mouth_openness_norm"]),
            mouth_openness_sd=sd_or_none(g["mouth_openness_norm"]),
            eye_openness_mean=mean_or_none(eye_mean_series),
            eye_openness_sd=sd_or_none(eye_mean_series),
            face_motion_mean=mean_or_none(g["face_motion_proxy"]),
            face_motion_sd=sd_or_none(g["face_motion_proxy"]),
            pose_visibility_mean=mean_or_none(g["pose_visibility_mean"]),
            shoulder_width_mean=mean_or_none(g["shoulder_width_norm"]),
            upper_body_motion_mean=mean_or_none(g["upper_body_motion_proxy"]),
            upper_body_motion_sd=sd_or_none(g["upper_body_motion_proxy"]),
            hand_motion_mean=mean_or_none(hand_motion_series),
            hand_motion_sd=sd_or_none(hand_motion_series),
            gesture_activity_mean=mean_or_none(g["gesture_activity_proxy"]),
            gesture_activity_sd=sd_or_none(g["gesture_activity_proxy"]),
            model_backend="mediapipe_holistic",
            model_version=str(g["model_version"].iloc[0]) if "model_version" in g.columns and len(g) else "unknown",
            qc_flag=qc_flag,
            qc_reason=qc_reason,
        ))

    return sorted(rows, key=lambda r: (r.session_id, r.phase_order))


def validate_outputs(
    metadata_df: pd.DataFrame,
    valid_input_df: pd.DataFrame,
    frame_rows: list[BehaviorFrameFeatureRow],
    phase_rows: list[BehaviorPhaseFeatureRow],
    model_qc_rows: list[BehaviorModelQCRow],
    args: argparse.Namespace,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    expected_sessions = int(metadata_df["session_id"].nunique())
    input_sessions = int(valid_input_df["session_id"].nunique()) if not valid_input_df.empty else 0
    frame_df = pd.DataFrame([asdict(r) for r in frame_rows])
    phase_df = pd.DataFrame([asdict(r) for r in phase_rows])
    qc_df = pd.DataFrame([asdict(r) for r in model_qc_rows])

    if len(model_qc_rows) != input_sessions:
        errors.append(f"Expected {input_sessions} behavior model QC rows for input-valid sessions, found {len(model_qc_rows)}.")

    n_processed = int(frame_df["behavior_frame_processed"].sum()) if not frame_df.empty else 0
    n_frame_rows = len(frame_rows)
    processing_pct = pct(n_processed, n_frame_rows)

    if n_frame_rows == 0:
        errors.append("No behavior frame features were generated.")
    if processing_pct < 80:
        warnings.append(f"Overall behavior frame processing coverage is low: {processing_pct}%.")

    if not qc_df.empty:
        low_sessions = int(qc_df["qc_flag"].isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]).sum())
        warn_sessions = int((qc_df["qc_flag"] == QC_WARNING).sum())
        if low_sessions > 0:
            warnings.append(f"{low_sessions} sessions have low/excluded/failed behavior model QC.")
        if warn_sessions > 0:
            warnings.append(f"{warn_sessions} sessions have warning-level behavior model QC.")

    if not phase_df.empty:
        low_phase_rows = int(phase_df["qc_flag"].isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]).sum())
        if low_phase_rows > 0:
            warnings.append(f"{low_phase_rows} behavior phase feature rows are low/excluded/failed.")

    return {
        "script": "code/process/video_behavior.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "n_sessions_with_valid_06a_input": input_sessions,
        "n_behavior_frame_rows": n_frame_rows,
        "n_behavior_processed_frames": n_processed,
        "behavior_processing_coverage_pct": processing_pct,
        "n_behavior_phase_rows": len(phase_rows),
        "n_behavior_model_qc_rows": len(model_qc_rows),
        "resize_width": int(args.resize_width),
        "behavior_every_n_valid_samples": int(args.behavior_every_n_valid_samples),
        "max_frames_per_session": args.max_frames_per_session,
        "analysis_start_phase_order": int(args.analysis_start_phase_order),
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(phase_rows: list[BehaviorPhaseFeatureRow], outputs: Path) -> None:
    import matplotlib.pyplot as plt

    df = pd.DataFrame([asdict(r) for r in phase_rows])
    if df.empty:
        return

    summary = df.groupby("phase_order")[["face_presence_pct", "pose_presence_pct", "hand_presence_pct"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary["phase_order"], summary["face_presence_pct"], marker="o", label="Face")
    ax.plot(summary["phase_order"], summary["pose_presence_pct"], marker="o", label="Pose")
    ax.plot(summary["phase_order"], summary["hand_presence_pct"], marker="o", label="Hand")
    ax.set_title("Video Behavior Detection Coverage by Phase")
    ax.set_xlabel("Phase order")
    ax.set_ylabel("Detected frames (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    path = outputs / "figures_svg" / "video_behavior" / "fig_video_behavior_detection_coverage.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)

    motion_cols = ["face_motion_mean", "upper_body_motion_mean", "gesture_activity_mean"]
    plot_df = df.groupby("phase_order")[motion_cols].mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for col in motion_cols:
        ax.plot(plot_df["phase_order"], plot_df[col], marker="o", label=col.replace("_mean", ""))
    ax.set_title("Video Behavior Motion Proxies by Phase")
    ax.set_xlabel("Phase order")
    ax.set_ylabel("Normalized motion proxy")
    ax.legend()
    fig.tight_layout()
    path = outputs / "figures_svg" / "video_behavior" / "fig_video_behavior_phase_motion.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)


def create_report_fragment(validation_report: dict[str, Any], model_qc_rows: list[BehaviorModelQCRow], outputs: Path) -> None:
    qc_df = pd.DataFrame([asdict(r) for r in model_qc_rows])
    if qc_df.empty:
        table_html = "<p>No video behavior QC rows generated.</p>"
    else:
        cols = [
            "session_id",
            "input_valid_frames_n",
            "processed_frames_n",
            "processing_coverage_pct",
            "face_presence_pct",
            "pose_presence_pct",
            "hand_presence_pct",
            "qc_flag",
            "qc_reason",
        ]
        table_html = qc_df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"
    html = f"""
<section id="video-behavior">
  <h2>Video Behavior Proxy Extraction</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Sessions with valid 06a input:</strong> {validation_report["n_sessions_with_valid_06a_input"]} / {validation_report["expected_sessions"]}</p>
  <p><strong>Frame-level behavior rows:</strong> {validation_report["n_behavior_frame_rows"]}</p>
  <p><strong>Processed frames:</strong> {validation_report["n_behavior_processed_frames"]}</p>
  <p><strong>Processing coverage:</strong> {validation_report["behavior_processing_coverage_pct"]}%</p>
  <p><strong>Phase-level behavior rows:</strong> {validation_report["n_behavior_phase_rows"]}</p>
  <p><strong>Model backend:</strong> MediaPipe Holistic</p>

  <h3>Session-Level Behavior Model QC</h3>
  {table_html}
</section>
""".strip()
    path = outputs / "report_fragments" / "video_behavior_fragment.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NEUROSYNC video behavior proxy extraction.")
    parser.add_argument("--sessions", type=Path, default=Path("dataset/sessions"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--metadata-matrix", type=Path, default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"))
    parser.add_argument("--timeline-matrix", type=Path, default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"))
    parser.add_argument("--video-sample-features", type=Path, default=Path("outputs/matrices/video/video_sample_qc_features.csv"))
    parser.add_argument("--video-qc-matrix", type=Path, default=Path("outputs/qc/video/video_qc_matrix.csv"))
    parser.add_argument("--video-timecode-qc", type=Path, default=Path("outputs/qc/video/video_timecode_qc.csv"))
    parser.add_argument("--video-phase-coverage", type=Path, default=Path("outputs/qc/video/video_phase_coverage.csv"))
    parser.add_argument("--video-filename", type=str, default=DEFAULT_VIDEO_FILENAME)
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--analysis-start-phase-order", type=int, default=3)
    parser.add_argument("--behavior-every-n-valid-samples", type=int, default=1)
    parser.add_argument("--max-frames-per-session", type=int, default=None)
    parser.add_argument("--min-video-qc-level", type=str, default="low_confidence", choices=["pass", "warning", "low_confidence"])
    parser.add_argument("--mediapipe-backend", type=str, default="auto", choices=["auto", "legacy", "tasks"],
                        help="MediaPipe backend. auto uses legacy mp.solutions if available, otherwise Tasks API.")
    parser.add_argument("--mediapipe-task-model", type=Path, default=None,
                        help="Path to holistic_landmarker.task model file required when using MediaPipe Tasks API.")
    parser.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2],
                        help="Legacy mp.solutions only. Ignored by the Tasks API backend.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    return parser.parse_args()


def qc_level_filter(df: pd.DataFrame, min_level: str) -> set[str]:
    severity = {QC_PASS: 0, QC_WARNING: 1, QC_LOW_CONFIDENCE: 2, QC_EXCLUDE: 3, QC_FAIL: 4}
    max_allowed = severity[min_level]
    ok_flags = {flag for flag, sev in severity.items() if sev <= max_allowed}
    return set(df[df["qc_flag"].isin(ok_flags)]["session_id"])


def main() -> int:
    args = parse_args()

    if args.resize_width <= 0:
        print("ERROR: --resize-width must be > 0", file=sys.stderr)
        return 2
    if args.behavior_every_n_valid_samples < 1:
        print("ERROR: --behavior-every-n-valid-samples must be >= 1", file=sys.stderr)
        return 2

    sessions_root = args.sessions.resolve()
    outputs = args.outputs.resolve()
    ensure_dirs(outputs)

    required_paths = [
        args.metadata_matrix,
        args.timeline_matrix,
        args.video_sample_features,
        args.video_qc_matrix,
        args.video_timecode_qc,
        args.video_phase_coverage,
    ]
    for p in required_paths:
        if not p.exists():
            print(f"ERROR: required input does not exist: {p}", file=sys.stderr)
            return 2

    mediapipe_backend = require_mediapipe(args)
    mp_version = f"{mediapipe_backend.backend}|mediapipe-{mediapipe_backend.version}"

    metadata_df = pd.read_csv(args.metadata_matrix)
    sample_df = pd.read_csv(args.video_sample_features)
    video_qc_df = normalize_06a_qc_columns(pd.read_csv(args.video_qc_matrix))
    timecode_qc_df = normalize_06a_qc_columns(pd.read_csv(args.video_timecode_qc))

    valid_frames_df = select_valid_behavior_frames(sample_df, int(args.analysis_start_phase_order))

    if "phase_analysis_ok" in video_qc_df.columns:
        phase_ok = get_bool_col(video_qc_df, "phase_analysis_ok")
        video_qc_ok = video_qc_df[phase_ok].copy()
    else:
        video_qc_ok = video_qc_df.copy()

    ok_sessions_by_level = qc_level_filter(video_qc_ok, args.min_video_qc_level) if "qc_flag" in video_qc_ok.columns else set(video_qc_ok["session_id"])
    valid_frames_df = valid_frames_df[valid_frames_df["session_id"].isin(ok_sessions_by_level)].copy()

    warnings: list[WarningRow] = []
    frame_rows_all: list[BehaviorFrameFeatureRow] = []
    model_qc_rows: list[BehaviorModelQCRow] = []

    holistic = mediapipe_backend

    try:
        for session_id, session_frames in valid_frames_df.groupby("session_id"):
            meta_match = metadata_df[metadata_df["session_id"] == session_id]
            if meta_match.empty:
                warnings.append(WarningRow(utc_now_iso(), "warning", "metadata_missing_for_behavior", str(session_id), None, "Session missing from metadata during 06b."))
                continue
            metadata_row = meta_match.iloc[0]
            qc_match = video_qc_df[video_qc_df["session_id"] == session_id]
            video_qc_row = qc_match.iloc[0] if not qc_match.empty else None

            rows, model_qc = extract_frame_features_for_session(
                session_id=str(session_id),
                frames_df=session_frames,
                metadata_row=metadata_row,
                video_qc_row=video_qc_row,
                args=args,
                holistic=holistic,
                model_version=mp_version,
                warnings=warnings,
            )
            frame_rows_all.extend(rows)
            model_qc_rows.append(model_qc)
    finally:
        holistic.close()

    phase_rows = aggregate_phase_features(frame_rows_all)

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        valid_input_df=valid_frames_df,
        frame_rows=frame_rows_all,
        phase_rows=phase_rows,
        model_qc_rows=model_qc_rows,
        args=args,
    )

    frame_path = outputs / "matrices" / "video" / "video_behavior_frame_features.csv"
    phase_path = outputs / "matrices" / "video" / "video_behavior_phase_features.csv"
    qc_path = outputs / "qc" / "video" / "video_behavior_model_qc.csv"
    validation_path = outputs / "validation" / "video_behavior_validation_report.json"

    write_csv_dataclass(frame_path, frame_rows_all)
    write_csv_dataclass(phase_path, phase_rows)
    write_csv_dataclass(qc_path, model_qc_rows)
    validation_path.write_text(json.dumps(validation_report, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(phase_rows, outputs)
    create_report_fragment(validation_report, model_qc_rows, outputs)
    append_warnings(outputs, warnings)

    print("\nNEUROSYNC video behavior pipeline completed.")
    print(f"Sessions with valid 06a input: {validation_report['n_sessions_with_valid_06a_input']} / {validation_report['expected_sessions']}")
    print(f"Behavior frame rows: {validation_report['n_behavior_frame_rows']}")
    print(f"Processed behavior frames: {validation_report['n_behavior_processed_frames']}")
    print(f"Processing coverage: {validation_report['behavior_processing_coverage_pct']}%")
    print(f"Behavior phase rows: {validation_report['n_behavior_phase_rows']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    for p in [
        frame_path,
        phase_path,
        qc_path,
        validation_path,
        outputs / "figures_svg/video_behavior/fig_video_behavior_detection_coverage.svg",
        outputs / "figures_svg/video_behavior/fig_video_behavior_phase_motion.svg",
        outputs / "report_fragments/video_behavior_fragment.html",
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
