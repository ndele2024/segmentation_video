"""Suivi simple des personnes par appariement de centroïdes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.segmentation import PersonDetection
from app.utils import color_palette


@dataclass
class TrackState:
    """Etat d'une piste active."""

    centroid: tuple[int, int]
    missed_frames: int = 0


class PersonTracker:
    """Associe les detections d'une image aux identifiants precedents."""

    def __init__(self, max_distance: float = 80.0, max_missed_frames: int = 10) -> None:
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames
        self.next_person_id = 1
        self.tracks: dict[int, TrackState] = {}
        self.palette = color_palette()

    def assign(self, detections: list[PersonDetection]) -> list[PersonDetection]:
        """Assigne un identifiant stable et une couleur a chaque detection."""

        unmatched_track_ids = set(self.tracks.keys())

        for detection in detections:
            matched_id = self._find_best_track(detection.centroid, unmatched_track_ids)
            if matched_id is None:
                matched_id = self.next_person_id
                self.next_person_id += 1

            unmatched_track_ids.discard(matched_id)
            self.tracks[matched_id] = TrackState(centroid=detection.centroid, missed_frames=0)
            detection.person_id = matched_id
            detection.color = self.palette[(matched_id - 1) % len(self.palette)]

        for track_id in list(unmatched_track_ids):
            state = self.tracks[track_id]
            state.missed_frames += 1
            if state.missed_frames > self.max_missed_frames:
                del self.tracks[track_id]

        return detections

    def _find_best_track(self, centroid: tuple[int, int], candidate_ids: set[int]) -> int | None:
        if not candidate_ids:
            return None

        best_id = None
        best_distance = float("inf")
        centroid_array = np.array(centroid, dtype=np.float32)

        for track_id in candidate_ids:
            track_centroid = np.array(self.tracks[track_id].centroid, dtype=np.float32)
            distance = float(np.linalg.norm(centroid_array - track_centroid))
            if distance < best_distance and distance <= self.max_distance:
                best_distance = distance
                best_id = track_id

        return best_id
