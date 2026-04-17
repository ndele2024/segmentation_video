"""Fonctions utilitaires pour les conversions et le codage spatial."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class PersonDescription:
    """Description encodee d'une personne dans l'image."""

    person_id: int
    vertical_code: str
    horizontal_code: str
    depth_code: str

    @property
    def label(self) -> str:
        return f"{self.person_id:02d}-{self.vertical_code}-{self.horizontal_code}-{self.depth_code}"


def color_palette() -> list[tuple[int, int, int]]:
    """Palette BGR pour les masques et contours."""

    return [
        (255, 99, 71),
        (60, 179, 113),
        (65, 105, 225),
        (238, 130, 238),
        (255, 215, 0),
        (0, 206, 209),
        (255, 140, 0),
        (199, 21, 133),
    ]


def normalize_to_uint8(values: np.ndarray) -> np.ndarray:
    """Normalise un tableau sur [0, 255] en uint8."""

    data = values.astype(np.float32)
    min_val = float(np.min(data))
    max_val = float(np.max(data))
    if max_val - min_val < 1e-6:
        return np.zeros_like(data, dtype=np.uint8)
    normalized = (data - min_val) / (max_val - min_val)
    return (normalized * 255.0).clip(0, 255).astype(np.uint8)


def compute_centroid(mask: np.ndarray) -> tuple[int, int] | None:
    """Calcule le centre de masse d'un masque binaire."""

    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return int(np.mean(xs)), int(np.mean(ys))


def encode_vertical(y: int, height: int) -> str:
    """Code vertical H/C/B."""

    ratio = y / max(height, 1)
    if ratio < 1 / 3:
        return "H"
    if ratio < 2 / 3:
        return "C"
    return "B"


def encode_horizontal(x: int, width: int) -> str:
    """Code horizontal EG/G/M/D/ED."""

    ratio = x / max(width, 1)
    if ratio < 0.2:
        return "EG"
    if ratio < 0.4:
        return "G"
    if ratio < 0.6:
        return "M"
    if ratio < 0.8:
        return "D"
    return "ED"


def encode_depth(depth_value: int) -> str:
    """Code profondeur TP/P/MD/L/TL.

    On interprete les valeurs elevees comme proches.
    """

    if depth_value >= 205:
        return "TP"
    if depth_value >= 155:
        return "P"
    if depth_value >= 105:
        return "MD"
    if depth_value >= 55:
        return "L"
    return "TL"


def build_person_description(person_id: int, centroid: tuple[int, int], depth_map: np.ndarray) -> PersonDescription:
    """Construit le libelle encode a partir du centre et de la profondeur locale."""

    x, y = centroid
    height, width = depth_map.shape[:2]
    depth_value = int(depth_map[min(max(y, 0), height - 1), min(max(x, 0), width - 1)])
    return PersonDescription(
        person_id=person_id,
        vertical_code=encode_vertical(y, height),
        horizontal_code=encode_horizontal(x, width),
        depth_code=encode_depth(depth_value),
    )


def ensure_same_size(images: Iterable[np.ndarray]) -> list[np.ndarray]:
    """Materialise une sequence d'images pour un traitement uniforme."""

    return [image for image in images]
