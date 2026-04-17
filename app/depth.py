"""Estimation monoculaire de profondeur avec repli heuristique."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from app.config import AppConfig
from app.utils import normalize_to_uint8


@dataclass
class DepthResult:
    """Conteneur du resultat de profondeur."""

    grayscale_map: np.ndarray
    provider_name: str


class DepthEstimator:
    """Essaie MiDaS, puis retombe sur une estimation heuristique si besoin."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.transform = None
        self.provider_name = "heuristic"
        self._initialize_provider()

    def _initialize_provider(self) -> None:
        try:
            self.model = torch.hub.load(self.config.midas_hub_repo, self.config.midas_model_type)
            transforms = torch.hub.load(self.config.midas_hub_repo, "transforms")
            self.transform = transforms.small_transform
            self.model.to(self.device)
            self.model.eval()
            self.provider_name = self.config.midas_model_type
        except Exception:
            self.model = None
            self.transform = None
            self.provider_name = "heuristic"

    def estimate(self, frame_bgr: np.ndarray) -> DepthResult:
        """Retourne une carte de profondeur en niveaux de gris."""

        if self.model is not None and self.transform is not None:
            try:
                return DepthResult(grayscale_map=self._estimate_with_midas(frame_bgr), provider_name=self.provider_name)
            except Exception:
                self.model = None
                self.transform = None
                self.provider_name = "heuristic"

        return DepthResult(grayscale_map=self._estimate_heuristic(frame_bgr), provider_name=self.provider_name)

    def _estimate_with_midas(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb_frame).to(self.device)
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb_frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = prediction.cpu().numpy()
        return normalize_to_uint8(depth)

    def _estimate_heuristic(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Approximation de profondeur sans modele externe.

        On combine luminance, gradient et position verticale pour fournir
        une vue exploitable si MiDaS n'est pas disponible.
        """

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        sobel_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(sobel_x, sobel_y)

        height, width = gray.shape
        vertical_prior = np.linspace(0.2, 1.0, height, dtype=np.float32).reshape(height, 1)
        vertical_prior = np.repeat(vertical_prior, width, axis=1)

        depth_like = 0.45 * blur.astype(np.float32) + 0.35 * gradient + 0.20 * (vertical_prior * 255.0)
        return normalize_to_uint8(depth_like)
