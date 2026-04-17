"""Orchestration du pipeline de vision."""

from __future__ import annotations

import matplotlib.pyplot as plt

from app.config import AppConfig
from app.depth import DepthEstimator
from app.renderer import FourPanelRenderer
from app.segmentation import PersonSegmenter, build_segmentation_overlay
from app.tracker import PersonTracker
from app.video_source import VideoSource


class SceneDescriptionApp:
    """Coordonne lecture video, inference et affichage."""

    def __init__(self, source: VideoSource, config: AppConfig) -> None:
        self.source = source
        self.config = config
        self.segmenter = PersonSegmenter(config)
        self.tracker = PersonTracker()
        self.depth_estimator = DepthEstimator(config)
        self.renderer = FourPanelRenderer(max_fps=config.max_fps)

    def run(self) -> None:
        """Boucle principale."""

        plt.ion()
        try:
            while True:
                frame = self.source.read()
                if frame is None:
                    break

                detections = self.segmenter.detect(frame)
                detections = self.tracker.assign(detections)
                depth_result = self.depth_estimator.estimate(frame)
                segmentation = build_segmentation_overlay(frame, detections)

                if not self.renderer.update(frame, segmentation, depth_result, detections):
                    break
        finally:
            self.source.release()
            self.renderer.close()
