# Stéréovision : hauteur d'un cube ArUco (et profondeur d'aiguille)

Deux webcams 1920×1080 calibrées en stéréo mesurent la position 3D d'un cube
portant des marqueurs ArUco, par rapport à un plan de référence (damier posé
à plat, puis surface du fantôme). Le cube sera fixé sur l'aiguille : sa hauteur
donne la profondeur d'enfoncement.

Le protocole de TP détaillé (montage, calibration, mesures, tableaux de
résultats, dépannage) est fourni à part.

## Scripts

| Script | Rôle |
|---|---|
| `camera_settings.py` | Réglages communs : index des caméras, résolution, **autofocus coupé**, `FOCUS` fixe |
| `capture.py` | Capture des paires de calibration (`s`), mise au point (`f`/`g`), couverture affichée |
| `calibrate.py` | Calibration individuelle + stéréo → `intrinsics.npz`, `stereo_params.npz` |
| `check_rectification.py` | Contrôle chiffré : écart vertical G/D, taille des cases, distance |
| `cube_height.py` | **Mesure** : plan (`p`), hauteur du cube (`m`), aiguille (`z`) |
| `aruco_stereo.py` | Bibliothèque : détection, triangulation, plan, pose du cube, aiguille |
| `simulation.py` | Banc stéréo virtuel (25 cm) : `python simulation.py` fait toute la chaîne |
| `test_aruco_stereo.py` | Tests (`python -m pytest test_aruco_stereo.py`, ~5 min) |
| `generate_markers.py` | Marqueurs ArUco imprimables à l'échelle |
| `triangulate.py` | Ancienne démo : triangulation d'un coin du damier |

Tous les fichiers doivent être **dans le même dossier**.

## Matériel (valeurs par défaut du code)

- Damier 8×7 cases de 20 mm → 7×6 coins intérieurs (`CHECKERBOARD`, `SQUARE_SIZE`).
- Cube de l'autre groupe : `DICT_4X4_50`, ids **5-9** (aiguille) ou 0-4 (sonde),
  arête 30 mm, marqueurs 24 mm centrés. Faces : id+0 dessus (+Z), +1 = +X,
  +2 = -X, +3 = +Y, +4 = -Y (modèle `cube_board()` de `poc_tracking_aruco.py`).
- Caméras à ~25 cm de la zone de mesure, convergentes, en plongée (45-60°).

## Enchaînement

```
capture.py  →  calibrate.py  →  check_rectification.py  →  cube_height.py
 (25-30 paires)   (RMS < 0,5 px,      (écart vertical < 2 px,     p : plan (damier seul)
                   stéréo < 1 px)      case 20,0 ± 0,15 mm)        m : mesure de hauteur
```

`cube_height.py` affiche la hauteur du **point le plus bas du cube** (0 mm s'il
est posé sur le damier, quelle que soit la face posée ; égale à l'épaisseur
d'une cale), du centre et du point le plus haut. `m` moyenne 30 images et
ajoute une ligne à `mesures_hauteur.csv` (séparateur `;`, virgule décimale :
s'ouvre directement dans Excel).

## Principe

1. Détection ArUco / damier sur les images **brutes**, puis rectification des
   seuls coins (`cv2.undistortPoints` avec R1/P1, R2/P2) : champ complet.
2. Contrôle épipolaire : un même point doit être sur la même ligne dans les deux
   images rectifiées (tolérance 5 px), sinon il est rejeté avec la raison affichée.
3. Triangulation des coins, pose du cube par ajustement 3D-3D (Kabsch) sur le
   modèle : pas d'ambiguïté même avec une seule face vue.
4. Hauteurs = distances signées au plan du damier (moyenné sur 15 images).

## Précision

Simulation (banc virtuel à 25 cm, calibration refaite à partir d'images
virtuelles) : hauteur du cube à ±0,1 mm. Avec des erreurs de calibration
réalistes, l'erreur reste < 0,4 mm si l'écart vertical est < 2 px, et < 1 mm
jusqu'à ~10 px : le plan et le cube étant mesurés au même endroit avec la même
calibration, l'essentiel des erreurs se compense. Le bruit de profondeur vaut
≈ Z²/(f·B) par pixel de disparité, soit ≈ 0,3 mm/px à 25 cm.

## Fichiers produits (non versionnés)

`calibration_images/`, `stereo_params.npz` (33 Mo, trop gros pour GitHub),
`reference_plane.npz`, `needle_tip.npz`, `mesures_hauteur.csv`, `cube_log.csv`,
`captures/`. Le plan et la tare mémorisent la calibration utilisée et sont
ignorés si la calibration change.
