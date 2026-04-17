# Version procedurale de l'application

Cette variante propose la meme application de description d'environnement, mais avec une architecture plus simple basee sur des scripts et des fonctions.

## Contenu

- `main.py` : script principal.
- `settings.py` : parametres globaux.
- `source_utils.py` : choix et lecture de la source video.
- `vision_functions.py` : YOLO, suivi simple, segmentation et annotations.
- `depth_functions.py` : estimation de profondeur.
- `display_functions.py` : affichage `matplotlib`.
- `models/yolo11n-seg.pt` : modele YOLO telecharge localement.

## Lancement

```bash
cd procedural_app
python main.py
```

## Choix techniques

- Le modele de segmentation utilise est `yolo11n-seg.pt`, telecharge dans le dossier du projet.
- L'application reste volontairement procedurale : listes, dictionnaires et fonctions nommees clairement.
- Les identifiants de personnes sont conserves via un suivi simple par distance entre centroïdes.
- La profondeur essaie MiDaS si disponible via `torch.hub`, sinon une estimation heuristique prend le relais.

## Niveau de code vise

Le code a ete ecrit dans un style intermediaire :

- structure simple,
- peu d'abstraction,
- fonctions separees par responsabilite,
- commentaires detailles pour faciliter l'apprentissage.
