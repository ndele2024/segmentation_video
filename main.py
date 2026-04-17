"""Point d'entree de l'application."""

from __future__ import annotations

from app.config import DEFAULT_CONFIG
from app.pipeline import SceneDescriptionApp
from app.video_source import VideoSource, ask_video_source


def main() -> None:
    """Lance l'application de description d'environnement."""

    source_config = ask_video_source()
    source = VideoSource(source_config)
    app = SceneDescriptionApp(source=source, config=DEFAULT_CONFIG)
    app.run()


if __name__ == "__main__":
    main()
