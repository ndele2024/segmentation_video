"""Fonctions procedurales pour l'estimation de profondeur."""

from __future__ import annotations

import cv2
import numpy as np
import torch


MIDAS_CACHE = {
    "model": None,
    "transform": None,
    "provider": None,
    "attempted": False,
}


def normalize_array_to_uint8(values: np.ndarray) -> np.ndarray:
    """Normalise un tableau numerique sur l'intervalle [0, 255].

    Cette fonction est utile pour convertir une sortie de modele ou une carte
    heuristique en image affichable avec `matplotlib` en niveaux de gris.
    La normalisation est lineaire, ce qui preserve l'ordre relatif des valeurs.

    Args:
        values: tableau numpy de type quelconque.

    Returns:
        np.ndarray: tableau uint8 pret pour l'affichage.
    """

    data = values.astype(np.float32)
    min_value = float(np.min(data))
    max_value = float(np.max(data))

    if max_value - min_value < 1e-6:
        return np.zeros_like(data, dtype=np.uint8)

    normalized = (data - min_value) / (max_value - min_value)
    return (normalized * 255.0).clip(0, 255).astype(np.uint8)


def load_midas_once(settings: dict) -> tuple[object | None, object | None, str]:
    """Charge MiDaS une seule fois puis met le resultat en cache.

    Le but est d'eviter un rechargement couteux du modele a chaque image.
    On memorise a la fois le succes et l'echec : si le chargement echoue
    une fois, on ne retente pas inutilement a chaque frame.

    Args:
        settings: dictionnaire contenant le nom du depot et du modele MiDaS.

    Returns:
        tuple: `(model, transform, provider_name)` si disponible,
        sinon `(None, None, "heuristic")`.
    """

    if MIDAS_CACHE["attempted"]:
        return MIDAS_CACHE["model"], MIDAS_CACHE["transform"], MIDAS_CACHE["provider"]

    MIDAS_CACHE["attempted"] = True

    try:
        model = torch.hub.load(settings["midas_repo"], settings["midas_model_type"])
        transforms = torch.hub.load(settings["midas_repo"], "transforms")
        transform = transforms.small_transform

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        MIDAS_CACHE["model"] = model
        MIDAS_CACHE["transform"] = transform
        MIDAS_CACHE["provider"] = settings["midas_model_type"]
    except Exception:
        MIDAS_CACHE["model"] = None
        MIDAS_CACHE["transform"] = None
        MIDAS_CACHE["provider"] = "heuristic"

    return MIDAS_CACHE["model"], MIDAS_CACHE["transform"], MIDAS_CACHE["provider"]


def estimate_depth_with_midas(frame_bgr: np.ndarray, model, transform) -> np.ndarray:
    """Calcule une carte de profondeur avec MiDaS.

    L'image OpenCV est d'abord convertie en RGB car MiDaS attend ce format.
    Ensuite, on applique la transformation officielle, on lance l'inference
    PyTorch, puis on redimensionne la sortie a la taille originale de l'image.

    Args:
        frame_bgr: image d'entree au format OpenCV.
        model: modele MiDaS deja charge.
        transform: pre-traitement officiel associe au modele.

    Returns:
        np.ndarray: carte de profondeur normalisee en uint8.
    """

    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_batch = transform(rgb_frame).to(device)

    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=rgb_frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    return normalize_array_to_uint8(depth_map)


def estimate_depth_with_heuristic(frame_bgr: np.ndarray) -> np.ndarray:
    """Construit une pseudo-profondeur lorsque MiDaS n'est pas disponible.

    Cette methode n'est pas une vraie profondeur metrique. Elle combine :
    - la luminance,
    - les gradients de l'image,
    - un a priori vertical.

    Cela permet d'obtenir une carte visuellement informative meme hors ligne,
    ce qui rend l'application toujours fonctionnelle sur une machine simple.

    Args:
        frame_bgr: image source.

    Returns:
        np.ndarray: carte grayscale de type uint8.
    """

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    sobel_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)

    height, width = gray.shape
    vertical_prior = np.linspace(0.2, 1.0, height, dtype=np.float32).reshape(height, 1)
    vertical_prior = np.repeat(vertical_prior, width, axis=1)

    depth_like = 0.45 * blurred.astype(np.float32) + 0.35 * gradient + 0.20 * (vertical_prior * 255.0)
    return normalize_array_to_uint8(depth_like)


def estimate_depth_map(frame_bgr: np.ndarray, settings: dict) -> dict:
    """Fournit la meilleure estimation de profondeur disponible.

    La fonction essaie d'abord MiDaS car c'est l'option la plus riche
    semantiquement. Si le modele n'est pas accessible ou echoue, on repasse
    automatiquement a une solution heuristique afin que l'application ne se bloque pas.

    Args:
        frame_bgr: image d'entree.
        settings: dictionnaire de configuration.

    Returns:
        dict: contient `depth_map` pour l'affichage et `provider` pour
        indiquer a l'utilisateur quelle methode a ete utilisee.
    """

    model, transform, provider_name = load_midas_once(settings)

    if model is not None and transform is not None:
        try:
            depth_map = estimate_depth_with_midas(frame_bgr, model, transform)
            return {"depth_map": depth_map, "provider": provider_name}
        except Exception:
            pass

    depth_map = estimate_depth_with_heuristic(frame_bgr)
    return {"depth_map": depth_map, "provider": "heuristic"}
