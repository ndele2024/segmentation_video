"""Application procedurale de description d'environnement en temps reel.

Cette version privilegie une programmation simple basee sur des fonctions
et des scripts, sans classes utilisateur.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from depth_functions import estimate_depth_map
from display_functions import initialize_figure, render_four_sections
from settings import APP_SETTINGS
from source_utils import ask_user_for_source, open_video_source, read_next_frame, release_video_source
from vision_functions import (
    assign_tracking_ids,
    create_information_view,
    create_segmentation_view,
    detect_people_with_yolo,
    load_yolo_model,
)


def run_application() -> None:
    """Lance toute l'application de maniere sequentielle.

    Cette fonction joue le role d'orchestrateur principal.
    Elle :
    1. demande la source video a l'utilisateur,
    2. ouvre la webcam ou le fichier,
    3. charge le modele YOLO de segmentation,
    4. initialise la fenetre matplotlib en 4 panneaux,
    5. traite les images dans une boucle jusqu'a la fin ou la fermeture.

    Le choix d'une fonction centrale unique rend le programme plus lisible
    pour un niveau intermediaire : toute la logique globale se trouve ici,
    tandis que les details techniques sont delegues a d'autres fonctions.
    """

    source_config = ask_user_for_source()
    capture = open_video_source(source_config, APP_SETTINGS)
    model = load_yolo_model(APP_SETTINGS["model_path"])
    tracking_state = {"next_id": 1, "tracks": {}}

    plt.ion()
    figure_data = initialize_figure()

    try:
        while True:
            frame = read_next_frame(capture)
            if frame is None:
                print("Fin du flux video.")
                break

            detections = detect_people_with_yolo(model, frame, APP_SETTINGS)
            detections = assign_tracking_ids(detections, tracking_state, APP_SETTINGS)

            depth_result = estimate_depth_map(frame, APP_SETTINGS)
            segmentation_view = create_segmentation_view(frame, detections, APP_SETTINGS["mask_alpha"])
            information_view = create_information_view(frame, detections, depth_result["depth_map"])

            is_window_open = render_four_sections(
                figure_data=figure_data,
                source_bgr=frame,
                segmentation_bgr=segmentation_view,
                depth_map=depth_result["depth_map"],
                information_bgr=information_view,
                depth_provider_name=depth_result["provider"],
                pause_time=1.0 / APP_SETTINGS["max_fps"],
            )

            if not is_window_open:
                print("Fenetre fermee par l'utilisateur.")
                break
    finally:
        release_video_source(capture)
        plt.close("all")


if __name__ == "__main__":
    run_application()
