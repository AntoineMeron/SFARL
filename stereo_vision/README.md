# Stéréovision

| Script | Rôle |
|---|---|
| `capture.py` | capture de paires d'images du damier (`s` = sauver) |
| `calibrate.py` | calibration intrinsèque + stéréo → `intrinsics.npz`, `stereo_params.npz` |
| `check_rectification.py` | contrôle visuel de la rectification (lignes épipolaires) |
| `triangulate.py` | triangulation d'un coin du damier |
| `aruco_stereo.py` | bibliothèque : détection ArUco, triangulation, plan, centre du cube |
| `cube_height.py` | **hauteur du cube ArUco et profondeur de l'aiguille** |
| `generate_markers.py` | marqueurs imprimables à la bonne taille |
| `test_aruco_stereo.py` | tests sur scène stéréo synthétique (`python -m pytest test_aruco_stereo.py`) |

## Profondeur de l'aiguille (cube ArUco de l'autre groupe)

Cube : `DICT_4X4_50`, ids **5-9 = aiguille** (0-4 = sonde, détecté automatiquement),
arête 30 mm, marqueurs 24 mm centrés. Faces : id+0 dessus (+Z), +1 = +X, +2 = -X,
+3 = +Y, +4 = -Y (même modèle que `cube_board()` de `poc_tracking_aruco.py`).
L'aiguille sort du centre de la face du dessous, selon -Z.

1. **Plan de la peau** : poser le damier de calibration à plat sur le fantôme,
   lancer `python cube_height.py`, vérifier « case 20.0/20 mm », puis `p`.
   Le plan est enregistré dans `phantom_plane.npz` : retirer le damier.
   Ne plus bouger les caméras ni le fantôme (sinon `p` pour oublier et refaire).
2. **Tare** : pointe de l'aiguille posée sur la peau → `z`. La distance centre du
   cube → pointe est mesurée et enregistrée dans `needle_tip.npz`
   (ou la mettre dans `CENTER_TO_TIP_MM` = 15 + longueur qui dépasse du cube).
3. Enfoncer : l'écran affiche la longueur **enfoncée le long de l'aiguille**, la
   profondeur verticale de la pointe et l'inclinaison. Tout est loggé dans
   `needle_log.csv`.

Calcul : pose 3D du cube par ajustement 3D-3D (Kabsch) des coins triangulés sur
le modèle (pas d'ambiguïté même avec une seule face visible), axe de l'aiguille =
-Z du cube, intersection avec le plan → point d'entrée,
`enfoncée = (centre → pointe) − (centre → peau le long de l'axe)`.

Touches : `p` plan, `z` tare, `c` sauver la paire brute dans `captures/`, `q` quitter.
Hors ligne : `python cube_height.py --images captures/xxx_left.png captures/xxx_right.png`.

`RECTIFY_MODE = "points"` (défaut) : détection sur les images brutes puis
rectification des seuls coins → champ complet. `"remap"` : images rectifiées,
mais avec `alpha=0` il ne reste que ~50 % du champ.

### Limite de la calibration actuelle

Le modèle de distorsion de la caméra **gauche** (k3 = −5,4) n'est plus inversible
à plus de ~775 px du centre (≈ 26 % de l'image, les coins). Les marqueurs qui y
tombent sont ignorés. `calibrate.py` essaie désormais, pour CHAQUE caméra, les
modèles « k1 k2 k3 », « k1 k2 » et « k1 », et garde le plus précis parmi ceux qui
restent valides sur toute l'image (le bon choix peut différer entre les caméras).

### Tests

`python -m pytest test_aruco_stereo.py` : scènes synthétiques rendues avec la vraie
calibration si `stereo_params.npz` est présent. Résultats : case du damier
20,00 mm, longueur enfoncée à ±0,2 mm, inclinaison à ±0,3°, en mode `points`
comme en mode `remap`.
