"""Configuration centrale de l'application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Parametres principaux de l'application."""

    segmentation_confidence: float = 0.35
    segmentation_iou: float = 0.5
    frame_width: int = 960
    frame_height: int = 540
    max_fps: int = 20
    yolo_candidates: tuple[str, ...] = ("yolo11n-seg.pt", "yolov8n-seg.pt")
    midas_model_type: str = "MiDaS_small"
    midas_hub_repo: str = "intel-isl/MiDaS"
    temp_dir: Path = Path("tmp")


DEFAULT_CONFIG = AppConfig()
