"""Gestion de la source video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoSourceConfig:
    """Parametres d'ouverture de la source video."""

    source_type: str
    video_path: Path | None = None
    webcam_index: int = 0
    frame_width: int = 960
    frame_height: int = 540


class VideoSource:
    """Encapsule VideoCapture et homogenise la lecture."""

    def __init__(self, config: VideoSourceConfig) -> None:
        self.config = config
        if config.source_type == "webcam":
            self.capture = cv2.VideoCapture(config.webcam_index)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
        else:
            if config.video_path is None:
                raise ValueError("Un chemin video est requis pour une source de type fichier.")
            self.capture = cv2.VideoCapture(str(config.video_path))

        if not self.capture.isOpened():
            raise RuntimeError("Impossible d'ouvrir la source video selectionnee.")

    def read(self) -> np.ndarray | None:
        """Lit une image et la retourne au format BGR."""

        success, frame = self.capture.read()
        if not success:
            return None
        return frame

    def release(self) -> None:
        """Libere la ressource video."""

        self.capture.release()


def ask_video_source() -> VideoSourceConfig:
    """Demande a l'utilisateur s'il veut utiliser la webcam ou un fichier."""

    print("Choisissez la source video :")
    print("1 - Webcam")
    print("2 - Fichier video")

    while True:
        choice = input("Votre choix (1/2) : ").strip()
        if choice == "1":
            return VideoSourceConfig(source_type="webcam")
        if choice == "2":
            path_text = input("Chemin du fichier video : ").strip().strip('"')
            path = Path(path_text)
            if path.exists():
                return VideoSourceConfig(source_type="file", video_path=path)
            print("Le fichier indique est introuvable. Reessayez.")
            continue
        print("Choix invalide. Entrez 1 pour webcam ou 2 pour fichier.")
