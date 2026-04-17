"""Rendu des quatre sections avec matplotlib."""

from __future__ import annotations

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from app.depth import DepthResult
from app.segmentation import PersonDetection
from app.utils import build_person_description


class FourPanelRenderer:
    """Construit et met a jour l'affichage 2x2."""

    def __init__(self, max_fps: int = 20) -> None:
        self.max_fps = max_fps
        self.figure, self.axes = plt.subplots(2, 2, figsize=(15, 9))
        self.figure.canvas.manager.set_window_title("Description d'environnement en temps reel")
        self.axes[0, 0].set_title("1. Source")
        self.axes[0, 1].set_title("2. Segmentation")
        self.axes[1, 0].set_title("3. Profondeur")
        self.axes[1, 1].set_title("4. Informations")

        for axis in self.axes.ravel():
            axis.axis("off")

        self.source_artist = None
        self.segmentation_artist = None
        self.depth_artist = None
        self.info_artist = None

    def update(
        self,
        source_bgr: np.ndarray,
        segmentation_bgr: np.ndarray,
        depth_result: DepthResult,
        detections: list[PersonDetection],
    ) -> bool:
        """Met a jour les quatre panneaux. Retourne False si la fenetre est fermee."""

        info_bgr = self._build_information_panel(source_bgr, depth_result.grayscale_map, detections)
        source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
        segmentation_rgb = cv2.cvtColor(segmentation_bgr, cv2.COLOR_BGR2RGB)
        info_rgb = cv2.cvtColor(info_bgr, cv2.COLOR_BGR2RGB)

        if self.source_artist is None:
            self.source_artist = self.axes[0, 0].imshow(source_rgb)
            self.segmentation_artist = self.axes[0, 1].imshow(segmentation_rgb)
            self.depth_artist = self.axes[1, 0].imshow(depth_result.grayscale_map, cmap="gray", vmin=0, vmax=255)
            self.info_artist = self.axes[1, 1].imshow(info_rgb)
        else:
            self.source_artist.set_data(source_rgb)
            self.segmentation_artist.set_data(segmentation_rgb)
            self.depth_artist.set_data(depth_result.grayscale_map)
            self.info_artist.set_data(info_rgb)

        self.axes[1, 0].set_title(f"3. Profondeur ({depth_result.provider_name})")
        self.figure.tight_layout()
        plt.pause(1 / max(self.max_fps, 1))
        return plt.fignum_exists(self.figure.number)

    def close(self) -> None:
        """Ferme la fenetre matplotlib."""

        plt.close(self.figure)

    def _build_information_panel(
        self,
        source_bgr: np.ndarray,
        depth_map: np.ndarray,
        detections: list[PersonDetection],
    ) -> np.ndarray:
        info = source_bgr.copy()

        for detection in detections:
            cv2.drawContours(info, [detection.contour], -1, detection.color, 2)
            cx, cy = detection.centroid
            cv2.circle(info, (cx, cy), 5, detection.color, -1)

            description = build_person_description(detection.person_id, detection.centroid, depth_map)
            text_origin = (min(cx + 10, info.shape[1] - 140), max(cy - 10, 25))
            cv2.putText(
                info,
                description.label,
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                detection.color,
                2,
                cv2.LINE_AA,
            )

        return info
