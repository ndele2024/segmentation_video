# Application de vision par ordinateur pour la description d'environnement

Cette application Python combine `OpenCV`, `YOLO` et `matplotlib` pour decrire un environnement reel a partir d'un flux video.

L'affichage est divise en quatre sections :

1. `Source` : image brute provenant d'une webcam ou d'un fichier video.
2. `Segmentation` : personnes detectees avec un masque colore superpose.
3. `Profondeur` : estimation de profondeur en niveaux de gris.
4. `Informations` : image source annotee avec contour, centre de masse et code de position.

## Installation

```bash
pip install -r requirements.txt
```

## Execution

```bash
python main.py
```

Au demarrage, le programme demande :

- `1` pour utiliser la webcam.
- `2` pour fournir le chemin d'un fichier video.

## Encodage des informations

Chaque personne detectee recoit un identifiant unique par image, puis un code :

- Hauteur : `H`, `C`, `B`
- Largeur : `EG`, `G`, `M`, `D`, `ED`
- Profondeur : `TP`, `P`, `MD`, `L`, `TL`

Exemple : `03-H-ED-TL`

## Choix techniques

- `YOLO segmentation` est utilise pour detecter uniquement la classe `person` et produire un masque precis.
- Un suivi leger par centroides conserve des identifiants stables d'une image a l'autre sans alourdir le pipeline.
- `MiDaS` est tente pour l'estimation monoculaire de profondeur via `torch.hub`.
- Si MiDaS n'est pas disponible localement ou ne peut pas etre telecharge, l'application utilise une estimation heuristique pour rester executable.
- `matplotlib` gere l'affichage 2x2 en temps reel afin de respecter la consigne de visualisation.
- Le code est separe en modules pour faciliter les tests, les extensions et la maintenance.

## Structure

```text
main.py
app/
  __init__.py
  config.py
  depth.py
  pipeline.py
  renderer.py
  segmentation.py
  tracker.py
  utils.py
  video_source.py
```

## Notes pratiques

- Lors du premier lancement, `YOLO` et `MiDaS` peuvent telecharger leurs poids si ceux-ci ne sont pas deja presents sur la machine.
- Si vous voulez une profondeur plus fiable hors ligne, vous pouvez conserver MiDaS en cache apres un premier lancement connecte a Internet.
