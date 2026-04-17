"""Fonctions de gestion de la source video."""

from __future__ import annotations

from pathlib import Path

import cv2


def ask_user_for_source() -> dict:
    """Demande a l'utilisateur s'il veut la webcam ou un fichier video.

    La fonction boucle tant qu'une saisie valide n'est pas fournie.
    On retourne un dictionnaire simple pour rester dans une approche
    procedurale legere, facile a comprendre et a modifier.

    Returns:
        dict: configuration minimale contenant le type de source
        et, si necessaire, le chemin du fichier video.
    """

    print("Choisissez la source video :")
    print("1 - Webcam")
    print("2 - Fichier video")

    while True:
        choice = input("Votre choix (1/2) : ").strip()

        if choice == "1":
            return {"source_type": "webcam", "webcam_index": 0}

        if choice == "2":
            path_text = input("Chemin du fichier video : ").strip().strip('"')
            video_path = Path(path_text)
            if video_path.exists():
                return {"source_type": "file", "video_path": video_path}
            print("Le fichier indique est introuvable. Reessayez.")
            continue

        print("Choix invalide. Tapez 1 pour webcam ou 2 pour fichier.")


def open_video_source(source_config: dict, settings: dict) -> cv2.VideoCapture:
    """Ouvre la source video selectionnee et retourne l'objet VideoCapture.

    Pour la webcam, on fixe une resolution cible afin d'obtenir un rendu
    plus stable dans les quatre panneaux matplotlib. Pour un fichier video,
    on laisse OpenCV ouvrir directement le chemin fourni.

    Args:
        source_config: dictionnaire produit par `ask_user_for_source`.
        settings: dictionnaire global de configuration.

    Returns:
        cv2.VideoCapture: objet pret a etre lu image par image.

    Raises:
        RuntimeError: si la source ne peut pas etre ouverte.
    """

    if source_config["source_type"] == "webcam":
        capture = cv2.VideoCapture(source_config["webcam_index"])
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings["frame_width"])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings["frame_height"])
    else:
        capture = cv2.VideoCapture(str(source_config["video_path"]))

    if not capture.isOpened():
        raise RuntimeError("Impossible d'ouvrir la source video selectionnee.")

    return capture


def read_next_frame(capture: cv2.VideoCapture):
    """Lit la prochaine image du flux video.

    La fonction renvoie `None` lorsque la lecture echoue, ce qui permet
    a la boucle principale de s'arreter proprement sans logique complexe.

    Args:
        capture: objet OpenCV deja ouvert.

    Returns:
        numpy.ndarray | None: image BGR si disponible, sinon `None`.
    """

    success, frame = capture.read()
    if not success:
        return None
    return frame


def release_video_source(capture: cv2.VideoCapture) -> None:
    """Libere explicitement la ressource video.

    Cette fonction isole la fermeture de la source pour garder la boucle
    principale simple et montrer une bonne hygiene de gestion des ressources.

    Args:
        capture: objet VideoCapture a fermer.
    """

    if capture is not None:
        capture.release()
