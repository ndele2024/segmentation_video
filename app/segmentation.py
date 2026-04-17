"""Detection et segmentation de personnes via YOLO."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import AppConfig
from app.utils import color_palette, compute_centroid


@dataclass
class PersonDetection:
    """Representation d'une personne detectee."""

    person_id: int
    mask: np.ndarray
    color: tuple[int, int, int]
    centroid: tuple[int, int]
    contour: np.ndarray


class PersonSegmenter:
    """Charge un modele YOLO de segmentation et filtre la classe 'person'."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.model = self._load_model()
        self.palette = color_palette()

    def _load_model(self) -> YOLO:
        last_error: Exception | None = None
        for candidate in self.config.yolo_candidates:
            try:
                return YOLO(candidate)
            except Exception as exc:  # pragma: no cover - depend de l'environnement.
                last_error = exc
        raise RuntimeError(
            "Impossible de charger un modele YOLO de segmentation. "
            "Verifiez la presence de 'yolo11n-seg.pt' ou 'yolov8n-seg.pt'."
        ) from last_error

    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        """Retourne la liste des personnes segmentees pour une image."""

        results = self.model.predict(
            source=frame_bgr,
            conf=self.config.segmentation_confidence,
            iou=self.config.segmentation_iou,
            verbose=False,
            classes=[0],
        )
        result = results[0]
        if result.masks is None or result.boxes is None:
            return []

        masks = result.masks.data.cpu().numpy()
        detections: list[PersonDetection] = []
        for mask_tensor in masks:
            mask = cv2.resize(mask_tensor, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            binary_mask = (mask > 0.5).astype(np.uint8)
            centroid = compute_centroid(binary_mask)
            if centroid is None:
                continue

            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea)
            detections.append(
                PersonDetection(
                    person_id=0,
                    mask=binary_mask,
                    color=(255, 255, 255),
                    centroid=centroid,
                    contour=contour,
                )
            )

        return detections


def build_segmentation_overlay(frame_bgr: np.ndarray, detections: list[PersonDetection], alpha: float = 0.45) -> np.ndarray:
    """Genere l'image de segmentation avec masques colores."""

    overlay = frame_bgr.copy()
    color_layer = np.zeros_like(frame_bgr)

    for detection in detections:
        color_layer[detection.mask > 0] = detection.color

    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, color_layer, alpha, 0.0)
    overlay[color_layer.sum(axis=2) > 0] = blended[color_layer.sum(axis=2) > 0]
    return overlay
