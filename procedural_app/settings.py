"""Parametres globaux de la version procedurale."""

from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

APP_SETTINGS = {
    "frame_width": 960,
    "frame_height": 540,
    "max_fps": 20,
    "mask_alpha": 0.45,
    "yolo_confidence": 0.35,
    "yolo_iou": 0.50,
    "tracking_max_distance": 80.0,
    "tracking_max_missed_frames": 10,
    "model_path": BASE_DIR / "models" / "yolo11n-seg.pt",
    "midas_model_type": "MiDaS_small",
    "midas_repo": "intel-isl/MiDaS",
}
