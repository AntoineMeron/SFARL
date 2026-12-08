# Suivi stéréo des dodécaèdres (sonde, aiguille, fantôme)

Le programme de suivi de l'autre groupe (`poc_tracking_aruco.py`) mesure chaque pose avec
**une** caméra : très bien dans le plan de l'image, mais imprécis en profondeur (plusieurs mm
dans l'axe de la caméra). `suivi_stereo.py` garde **tout** leur programme (fenêtres, touches,
calibrations, filtre de Kalman, enregistrement, lissage) et remplace seulement la mesure par
de la stéréo : précision ≈ 0,3 mm par pixel à 25 cm.

**Tous les fichiers doivent être dans le même dossier.**


## Version SIMPLE (branche `stereo-simple`) : à utiliser en premier

`python stereo_simple.py` : plaque + dodécaèdre de l'aiguille -> hauteur de la pointe,
**sans** filtre, **sans** secours mono, **sans** stabilisateur. Les deux caméras sont
affichées côte à côte, et cinq lignes (vert / orange / rouge) disent quelle étape bloque :
caméras, calibration (écart vertical), plaque, aiguille, pointe. Touches : `M` = mesure de
5 s (moyenne ± écart-type), `R` = CSV, `Q` = quitter. Le pivot (`pivot.npz`) se fait encore
avec `suivi_stereo.py` (touche `P`). `diag_stereo.py` donne le détail des rejets.

## Fichiers

| Fichier | Rôle |
|---|---|
| `reglages.py` | Réglages communs : index, résolution, mise au point et exposition de chaque caméra, planche ChArUco, planche peau |
| `capture_charuco.py` | Capture des paires de calibration (planche ChArUco, vues partielles acceptées) |
| `calibration_stereo.py` | Calibration des deux caméras (résolutions différentes acceptées) puis stéréo → `stereo_params.npz` |
| `controle_calibration.py` | Contrôle chiffré : écart vertical G/D, taille des cases, distance |
| `planche_peau.py` | (optionnel) planche ArUco ids 11-19 à poser sur le fantôme |
| `suivi_stereo.py` | **Suivi stéréo** (même interface que le programme d'origine) |
| `stereo_core.py` | Bibliothèque : rectification, triangulation, pose 3D (Kabsch), ChArUco |
| `poc_tracking_aruco.py` | Programme mono-caméra de l'autre groupe (toujours utilisable seul) |
| `lissage_trajectoire.py` | Lissage hors ligne de l'autre groupe (transmis sous le nom `Lissage.py`) |
| `dodecaedre.py`, `Aruco.py` | Feuilles de marqueurs de l'autre groupe |
| `simulation.py`, `test_suivi_stereo.py` | Banc virtuel et tests, sans caméras |

## Valeurs utilisées

| Grandeur | Valeur | Où |
|---|---|---|
| Arête du dodécaèdre (mesurée) | 18,0 mm | `poc_tracking_aruco.py` → `DODECA_EDGE` |
| Carré noir des marqueurs (mesuré) | 13,0 mm | `poc_tracking_aruco.py` → `DODECA_MARKER_LEN` |
| Ids | sonde 0-10, peau 11-19, plaque 20-31, aiguille 32-42 | `DICT_4X4_50` |
| Caméras (montage actuel : deux 8 MP rolling shutter) | 1600 × 1200 chacune | `reglages.py` → `SIZE_LEFT`, `SIZE_RIGHT` |
| Plus tard : caméra gauche global shutter IMX296 | 1456 × 1088 | `SIZE_LEFT`, puis recalibrer |
| Planche ChArUco | 7 × 5 cases de 30 mm, marqueurs 22 mm | `reglages.py` (à mesurer après impression) |
| Référence de hauteur | plan de la plaque fantôme (+ `PLATE_TO_SKIN_MM`, 0 par défaut) | `suivi_stereo.py` → `SKIN_REFERENCE` |

## Enchaînement

1. **Montage** : caméras fixées, ~15 cm d'écart, convergentes vers la zone de ponction à
   ~25 cm, plongée ~45°. Masquer la caméra de gauche : l'image de **gauche** doit devenir noire.
2. **Mise au point** : `python capture_charuco.py`, touches `f`/`g` (gauche) et `k`/`l`
   (droite) jusqu'à la netteté maximale, recopier les valeurs dans `FOCUS_LEFT` / `FOCUS_RIGHT`.
   **Exposition** (même fenêtre) : touches `-`/`+` pour les deux caméras. Prendre la valeur
   la plus courte (moins de flou) pour laquelle `lum` reste vers 90-160 et `sat` ≈ 0 %
   (texte vert) ; si c'est trop sombre, ajouter de la lumière plutôt que rallonger. Recopier
   dans `EXPOSURE_LEFT` / `EXPOSURE_RIGHT` (Windows : -7 = 8 ms, -8 = 4 ms, -9 = 2 ms).
   L'exposition ne change pas la calibration : elle peut être retouchée pendant le suivi (`+`/`-`).
3. **Capture** : `python capture_charuco.py`, 25 à 30 paires (`s`), planche immobile,
   inclinaisons variées, bords et coins de l'image couverts. Dodécaèdres hors du champ.
4. **Calibration** : `python calibration_stereo.py`. Viser RMS < 0,5 px par caméra (jusqu'à
   ~1 px acceptable), RMS stéréo < 1 px, aucun message ATTENTION.
5. **Contrôle** : `python controle_calibration.py` : écart vertical < 2 px, case 30,00 ± 0,15 mm.
6. **Plaque fantôme** (ids 20-31, `python Aruco.py` → `2_plaque_fantome.pdf`) : fixée, vue
   par les deux caméras. La hauteur et la profondeur de la pointe sont mesurées par rapport à
   son plan (`SKIN_REFERENCE = "plaque"`). Si la surface d'entrée est plus haute que la
   plaque, mettre cette hauteur dans `PLATE_TO_SKIN_MM`. Autres choix possibles :
   `"planche"` (planche peau ids 11-19, `planche_peau.py`) ou `"palpage"` (touches `3`/`4`).
7. **Suivi** : `python suivi_stereo.py`. Refaire les calibrations de l'instrument avec ce
   programme : pivot (`P`), axe (`A`), repère sonde (`1`/`2`). Les touches `3`/`4` ne servent
   qu'en mode `"palpage"`.
8. **Enregistrement** (`R`) puis `python lissage_trajectoire.py poses_<date>.csv` : inchangés.

## Ce qui change dans la mesure

- Marqueurs détectés sur les deux images **brutes**, coins rectifiés, contrôle épipolaire
  (même ligne à gauche et à droite, tolérance 5 px), triangulation.
- Pose de chaque objet par ajustement 3D-3D sur son modèle (celui de `dodeca_faces()`) :
  pas d'ambiguïté même avec une seule face ; faces vues de biais écartées ; marqueur dont
  l'écart au modèle dépasse 1 mm écarté (autocollant mal collé).
- Objet vu par **une seule** caméra : secours mono-caméra (leur `estimate_pose`), et le filtre
  de Kalman en tient compte (mesure moins fiable en profondeur).
- Le filtre, la plaque figée, le stabilisateur, les métriques et les CSV sont ceux du code
  d'origine. Les deux images ne sont pas rejetées sur un critère de temps (mouvements lents) :
  l'écart G/D moyen est affiché.

Modifications de `poc_tracking_aruco.py` (comportement inchangé) : dimensions mesurées du
dodécaèdre ; `Tracker.process` séparé en mesure + `filter_poses` ; covariance via la méthode
`Tracker.measurement_cov` ; boucle d'interface `run_tracking(tracker, source, K, dist)` avec une
source d'images (`MonoSource` pour une caméra, `StereoSource` pour deux).

## Nouveautés du 01/12/2026 (`poc_tracking_aruco.py`, valables aussi pour `suivi_stereo.py`)

- **Plaque fantôme figée** (`PLATE_FIXED = True`) : cherchée au lancement (moyenne de 30 images),
  puis plus jamais recalculée. Touche `F` pour la rechercher à nouveau si la caméra ou le fantôme a bougé.
- **Géométrie réelle des dodécaèdres** : `python poc_tracking_aruco.py geometrie --objet aiguille`
  (ou `sonde`, ou rien pour les deux). Tourner lentement l'objet jusqu'à ce que toutes les faces
  soient vertes, le calcul se lance seul → `geometrie_aiguille.npz` / `geometrie_sonde.npz`, chargés
  automatiquement par le suivi mono ET stéréo. Refaire ensuite P / A (aiguille) ou 1 / 2 (sonde).
  Simulation (collage à 0,3 mm et 1° près) : erreur sur une pointe à 100 mm de 3,6 mm à 0,6 mm.
- **Exposition fixe** (mono) : `--exposure -7`, touches `+` / `-` pendant le suivi.
- **Vitesse** : affichage limité à 30 images/s, fond de la grille 2D en cache, scans complets
  espacés quand la plaque est figée, horodatage des images à leur arrivée.

## Tests (banc virtuel)

`python -m pytest test_suivi_stereo.py` (~15 s) et `python simulation.py` (démo complète).
Caméras virtuelles 1456 × 1088 et 1600 × 1200 convergentes à 25 cm :

| Vérification | Résultat |
|---|---|
| Calibration ChArUco (2 résolutions) | baseline 149,98 mm (vraie 150), RMS stéréo 0,10 px |
| Poses sonde / aiguille / plaque | < 0,3 mm et < 0,5° |
| Profondeur de la pointe | ±0,1 mm (stéréo), ±0,3 mm (secours mono) |
| Orientation relative sonde / aiguille | < 0,5° |
| Leur boucle d'interface + `lissage_trajectoire.py` sur les CSV produits | fonctionne |

Le banc virtuel ne modélise ni le flou, ni les reflets, ni la désynchronisation des caméras,
ni les défauts de collage : la précision réelle sera à mesurer (cales, guide d'aiguille).
