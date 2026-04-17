"""Fonctions de vision : YOLO, suivi simple, rendu d'informations."""

from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO


def get_color_palette() -> list[tuple[int, int, int]]:
    """Retourne une petite palette BGR reutilisable.

    Chaque identifiant de personne se voit attribuer une couleur stable
    en fonction de son numero. Cela facilite la lecture simultanee entre
    la vue segmentation et la vue informations.

    Returns:
        list[tuple[int, int, int]]: liste de couleurs BGR.
    """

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


def load_yolo_model(model_path) -> YOLO:
    """Charge le modele YOLO de segmentation depuis le dossier local.

    Le fichier a deja ete telecharge dans `procedural_app/models`.
    Le chargement est isole dans une fonction dediee pour rendre `main.py`
    plus clair et permettre un remplacement facile du modele plus tard.

    Args:
        model_path: chemin local vers le poids YOLO.

    Returns:
        YOLO: modele pret pour l'inference.
    """

    return YOLO(str(model_path))


def compute_centroid(mask: np.ndarray) -> tuple[int, int] | None:
    """Calcule le centre de masse d'un masque binaire.

    On utilise la moyenne des coordonnees des pixels actifs.
    Si le masque est vide, on retourne `None` pour ignorer cette detection.

    Args:
        mask: masque binaire en uint8.

    Returns:
        tuple[int, int] | None: centre `(x, y)` ou `None`.
    """

    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return int(np.mean(xs)), int(np.mean(ys))


def detect_people_with_yolo(model: YOLO, frame_bgr: np.ndarray, settings: dict) -> list[dict]:
    """Detecte uniquement les personnes et prepare une structure simple.

    La sortie est une liste de dictionnaires, volontairement facile a lire
    et a manipuler dans une programmation procedurale. Chaque dictionnaire
    contient le masque, le contour et le centroide de la personne detectee.

    Args:
        model: modele YOLO de segmentation.
        frame_bgr: image source.
        settings: parametres d'inference.

    Returns:
        list[dict]: detections pretes a etre suivies puis dessinees.
    """

    results = model.predict(
        source=frame_bgr,
        conf=settings["yolo_confidence"],
        iou=settings["yolo_iou"],
        classes=[0],
        verbose=False,
    )

    result = results[0]
    if result.masks is None:
        return []

    detections = []
    masks = result.masks.data.cpu().numpy()

    for mask_tensor in masks:
        resized_mask = cv2.resize(
            mask_tensor,
            (frame_bgr.shape[1], frame_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        binary_mask = (resized_mask > 0.5).astype(np.uint8)
        centroid = compute_centroid(binary_mask)

        if centroid is None:
            continue

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        main_contour = max(contours, key=cv2.contourArea)

        detections.append(
            {
                "person_id": None,
                "mask": binary_mask,
                "centroid": centroid,
                "contour": main_contour,
                "color": (255, 255, 255),
            }
        )

    return detections


def find_best_matching_track(centroid: tuple[int, int], tracks: dict, settings: dict):
    """Recherche la piste existante la plus proche d'une detection.

    On applique une logique simple basee sur la distance euclidienne entre
    centroïdes. Cette solution n'est pas un tracker avance, mais elle suffit
    pour conserver des identifiants relativement stables dans un projet
    pedagogique ou intermediaire.

    Args:
        centroid: centre de la detection courante.
        tracks: etat actuel des pistes.
        settings: seuils de suivi.

    Returns:
        int | None: identifiant de piste compatible ou `None`.
    """

    best_track_id = None
    best_distance = float("inf")
    detection_point = np.array(centroid, dtype=np.float32)

    for track_id, track_data in tracks.items():
        track_point = np.array(track_data["centroid"], dtype=np.float32)
        distance = float(np.linalg.norm(detection_point - track_point))

        if distance <= settings["tracking_max_distance"] and distance < best_distance:
            best_distance = distance
            best_track_id = track_id

    return best_track_id


def assign_tracking_ids(detections: list[dict], tracking_state: dict, settings: dict) -> list[dict]:
    """Assigne des identifiants stables aux detections de l'image courante.

    Le dictionnaire `tracking_state` contient :
    - `next_id` : prochain identifiant libre,
    - `tracks` : pistes actives.

    Chaque detection est appariee a une piste existante ou cree une nouvelle
    piste si aucune correspondance n'est acceptable.

    Args:
        detections: detections de l'image actuelle.
        tracking_state: etat memorise entre les images.
        settings: configuration du suivi.

    Returns:
        list[dict]: memes detections, enrichies avec un id et une couleur.
    """

    palette = get_color_palette()
    tracks = tracking_state["tracks"]
    assigned_track_ids = set()

    for detection in detections:
        matched_id = find_best_matching_track(detection["centroid"], tracks, settings)

        if matched_id is not None and matched_id in assigned_track_ids:
            matched_id = None

        if matched_id is None:
            matched_id = tracking_state["next_id"]
            tracking_state["next_id"] += 1

        assigned_track_ids.add(matched_id)
        detection["person_id"] = matched_id
        detection["color"] = palette[(matched_id - 1) % len(palette)]

        tracks[matched_id] = {
            "centroid": detection["centroid"],
            "missed_frames": 0,
        }

    track_ids_to_remove = []
    for track_id, track_data in tracks.items():
        if track_id not in assigned_track_ids:
            track_data["missed_frames"] += 1
            if track_data["missed_frames"] > settings["tracking_max_missed_frames"]:
                track_ids_to_remove.append(track_id)

    for track_id in track_ids_to_remove:
        del tracks[track_id]

    return detections


def create_segmentation_view(frame_bgr: np.ndarray, detections: list[dict], alpha: float) -> np.ndarray:
    """Superpose des masques colores sur l'image source.

    La fonction construit une couche couleur vide, la remplit pour chaque
    personne detectee, puis fusionne cette couche avec l'image d'origine.
    Le parametre `alpha` controle l'intensite visuelle du masque.

    Args:
        frame_bgr: image source.
        detections: personnes detectees.
        alpha: coefficient de transparence du masque.

    Returns:
        np.ndarray: image BGR enrichie des masques.
    """

    color_layer = np.zeros_like(frame_bgr)

    for detection in detections:
        color_layer[detection["mask"] > 0] = detection["color"]

    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, color_layer, alpha, 0.0)
    output = frame_bgr.copy()
    colored_pixels = color_layer.sum(axis=2) > 0
    output[colored_pixels] = blended[colored_pixels]
    return output


def encode_vertical_position(y: int, image_height: int) -> str:
    """Encode la position verticale en H, C ou B.

    L'image est divisee en trois bandes de meme taille.

    Args:
        y: coordonnee verticale du centre.
        image_height: hauteur totale de l'image.

    Returns:
        str: code vertical.
    """

    ratio = y / max(image_height, 1)
    if ratio < 1 / 3:
        return "H"
    if ratio < 2 / 3:
        return "C"
    return "B"


def encode_horizontal_position(x: int, image_width: int) -> str:
    """Encode la position horizontale en cinq zones.

    Les zones utilisees sont :
    EG, G, M, D, ED.

    Args:
        x: coordonnee horizontale du centre.
        image_width: largeur totale de l'image.

    Returns:
        str: code horizontal.
    """

    ratio = x / max(image_width, 1)
    if ratio < 0.2:
        return "EG"
    if ratio < 0.4:
        return "G"
    if ratio < 0.6:
        return "M"
    if ratio < 0.8:
        return "D"
    return "ED"


def encode_depth_value(depth_value: int) -> str:
    """Transforme une valeur de profondeur en code qualitatif.

    Ici, les valeurs elevees sont interpretees comme plus proches.
    Le decoupage en cinq niveaux permet de produire l'encodage demande
    sans afficher un texte trop long.

    Args:
        depth_value: valeur locale lue dans la carte de profondeur.

    Returns:
        str: code de profondeur.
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


def build_encoded_label(person_id: int, centroid: tuple[int, int], depth_map: np.ndarray) -> str:
    """Construit le texte compact a afficher pres d'une personne.

    On combine :
    - l'identifiant stable,
    - la position verticale,
    - la position horizontale,
    - la categorie de profondeur.

    Args:
        person_id: identifiant suivi de la personne.
        centroid: centre de masse du masque.
        depth_map: carte de profondeur deja calculee.

    Returns:
        str: texte final du type `03-H-ED-TL`.
    """

    x, y = centroid
    image_height, image_width = depth_map.shape[:2]

    safe_x = min(max(x, 0), image_width - 1)
    safe_y = min(max(y, 0), image_height - 1)
    depth_value = int(depth_map[safe_y, safe_x])

    vertical_code = encode_vertical_position(y, image_height)
    horizontal_code = encode_horizontal_position(x, image_width)
    depth_code = encode_depth_value(depth_value)

    return f"{person_id:02d}-{vertical_code}-{horizontal_code}-{depth_code}"


def create_information_view(frame_bgr: np.ndarray, detections: list[dict], depth_map: np.ndarray) -> np.ndarray:
    """Cree l'image annotee contenant les informations de chaque personne.

    Pour chaque detection, la fonction dessine :
    - le contour du masque,
    - un petit cercle au centroide,
    - le code compact de localisation.

    La couleur est la meme que dans la vue segmentation afin que
    l'utilisateur puisse faire le lien rapidement entre les panneaux.

    Args:
        frame_bgr: image source.
        detections: liste des personnes detectees et suivies.
        depth_map: carte de profondeur pour encoder la distance.

    Returns:
        np.ndarray: image BGR annotee.
    """

    output = frame_bgr.copy()

    for detection in detections:
        contour = detection["contour"]
        color = detection["color"]
        centroid = detection["centroid"]
        person_id = detection["person_id"]

        cv2.drawContours(output, [contour], -1, color, 2)
        cv2.circle(output, centroid, 5, color, -1)

        label = build_encoded_label(person_id, centroid, depth_map)
        text_x = min(centroid[0] + 10, output.shape[1] - 150)
        text_y = max(centroid[1] - 10, 25)

        cv2.putText(
            output,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    return output
