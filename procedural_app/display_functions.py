"""Fonctions d'affichage des quatre panneaux."""

#from __future__ import annotations

import cv2
import matplotlib.pyplot as plt


def initialize_figure() -> dict:
    """Cree la fenetre matplotlib et ses quatre sections.

    On retourne un dictionnaire contenant la figure, les axes et les artistes.
    Ce format est volontairement simple : il remplace l'usage d'une classe
    d'affichage tout en restant lisible pour une architecture procedurale.

    Returns:
        dict: structure de travail pour les mises a jour successives.
    """

    figure, axes = plt.subplots(2, 2, figsize=(15, 9))
    figure.canvas.manager.set_window_title("Application procedurale de description d'environnement")

    axes[0, 0].set_title("1. Source")
    axes[0, 1].set_title("2. Segmentation")
    axes[1, 0].set_title("3. Profondeur")
    axes[1, 1].set_title("4. Informations")

    for axis in axes.ravel():
        axis.axis("off")

    return {
        "figure": figure,
        "axes": axes,
        "source_artist": None,
        "segmentation_artist": None,
        "depth_artist": None,
        "information_artist": None,
    }


def render_four_sections(
    figure_data: dict,
    source_bgr,
    segmentation_bgr,
    depth_map,
    information_bgr,
    depth_provider_name: str,
    pause_time: float,
) -> bool:
    """Met a jour les quatre zones de la fenetre matplotlib.

    La premiere fois, on cree les objets `imshow`. Ensuite, on modifie
    simplement leur contenu avec `set_data`, ce qui est plus efficace
    qu'une recreation complete a chaque image.

    Args:
        figure_data: dictionnaire produit par `initialize_figure`.
        source_bgr: image source.
        segmentation_bgr: image avec masques de segmentation.
        depth_map: carte de profondeur en niveaux de gris.
        information_bgr: image source annotee.
        depth_provider_name: nom de la methode de profondeur.
        pause_time: temps de pause matplotlib pour l'animation.

    Returns:
        bool: `True` si la fenetre existe encore, sinon `False`.
    """

    axes = figure_data["axes"]

    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
    segmentation_rgb = cv2.cvtColor(segmentation_bgr, cv2.COLOR_BGR2RGB)
    information_rgb = cv2.cvtColor(information_bgr, cv2.COLOR_BGR2RGB)

    if figure_data["source_artist"] is None:
        figure_data["source_artist"] = axes[0, 0].imshow(source_rgb)
        figure_data["segmentation_artist"] = axes[0, 1].imshow(segmentation_rgb)
        figure_data["depth_artist"] = axes[1, 0].imshow(depth_map, cmap="gray", vmin=0, vmax=255)
        figure_data["information_artist"] = axes[1, 1].imshow(information_rgb)
    else:
        figure_data["source_artist"].set_data(source_rgb)
        figure_data["segmentation_artist"].set_data(segmentation_rgb)
        figure_data["depth_artist"].set_data(depth_map)
        figure_data["information_artist"].set_data(information_rgb)

    axes[1, 0].set_title(f"3. Profondeur ({depth_provider_name})")
    figure_data["figure"].tight_layout()
    plt.pause(pause_time)

    return plt.fignum_exists(figure_data["figure"].number)
