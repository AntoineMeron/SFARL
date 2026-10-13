# Simulation aiguille – plan échographique

Simulateur géométrique qui détermine si une aiguille est visible dans le
plan d'observation d'une sonde échographique, à partir de la pose de
l'aiguille exprimée dans le repère de la sonde.

## Installation et tests

```bash
pip install numpy matplotlib pytest
python -m pytest
```

## Structure

```
src/
  geometry.py       distances, angles, intersections, entrée cutanée, empreinte de la sonde
  transforms.py     rotations, transformations homogènes, changement de repère
  classifier.py     classification IN_PLANE / OUT_OF_PLANE / NON_VISIBLE
  visualization.py  scène 3D matplotlib
tests/
  test_geometry.py          distances au plan
  test_needle_geometry.py   pointe, angle, intersections, champ, entrée, empreinte
  test_classifier.py        scénarios de classification
  test_transforms.py        rotations et changements de repère
```

## Repère de la sonde

| Axe | Direction |
|-----|-----------|
| `xS` | horizontale dans l'image |
| `yS` | perpendiculaire au plan échographique (hors-plan) |
| `zS` | profondeur (`zS = 0` : surface du fantôme, `zS > 0` : dans le fantôme) |

Le repère est direct (`xS × yS = zS`). Le plan échographique est `yS = 0`,
de normale `n = [0, 1, 0]`. Les longueurs sont en millimètres.

## Modèle

### Aiguille

Segment défini par son origine `OA`, sa direction unitaire `u` (de l'origine
vers la pointe) et sa longueur `L` :

```
A(t) = OA + t·u,   0 <= t <= L        pointe = OA + L·u
```

L'origine `OA` n'est pas forcément sur la peau (moyeu au-dessus de la peau,
point déjà enfoncé…). Le **point d'entrée cutané** `E` est l'intersection de
l'axe de l'aiguille avec `zS = 0` :

```
t_E = -OA_z / u_z          E = OA + t_E·u
```

Si `|OA_z| <= surface_tolerance`, l'origine est prise telle quelle comme
entrée (évite qu'une petite erreur sur `zS` déplace l'entrée de plusieurs
centimètres pour une aiguille rasante).

### Distances et angle

```
d(P) = n · (P - O_plan)                distance signée au plan
θ    = arcsin(|u · n|)                 angle aiguille / plan, entre 0° et 90°
```

### Zone observée

Ce n'est pas le plan seul mais une **tranche** autour de lui, limitée au champ
de l'image :

```
-field_width/2 <= xS <= field_width/2
 |yS| <= distance_tolerance            (demi-épaisseur du faisceau)
 0 <= zS <= field_depth
```

Un segment est « dans la zone observée » s'il touche ce volume
(`segment_intersects_field_volume`). Une pointe qui s'arrête dans la tranche
sans avoir traversé `yS = 0` est donc visible.

### Empreinte de la sonde

La sonde est un rectangle posé sur `zS = 0`, centré sur l'origine :
`probe_width` selon `xS`, `probe_length` selon `yS`. Le point d'entrée cutané
`E` doit être **hors de ce rectangle agrandi de `probe_safety_margin`** :

```
|E_x| >= probe_width/2  + marge     (approche in-plane, côté long)
 OU
|E_y| >= probe_length/2 + marge     (approche out-of-plane, côté court)
```

### Conditions de pénétration

L'aiguille doit s'enfoncer dans le fantôme : `u_z > 0`, et sa pointe doit
atteindre la surface (`t_E <= L`). Sinon elle est `NON_VISIBLE`.

## Classification

Une fois les conditions de pénétration et d'empreinte satisfaites :

| Classe | Critères |
|--------|----------|
| `IN_PLANE` | origine **et** pointe à `|yS| <= distance_tolerance`, angle hors-plan `<= angle_tolerance_degrees`, segment touchant la zone observée |
| `OUT_OF_PLANE` | segment touchant la zone observée, sans être `IN_PLANE` (il peut traverser `yS = 0` ou s'arrêter dans la tranche) |
| `NON_VISIBLE` | tout le reste |

Le champ `reason` du résultat indique la première cause d'un `NON_VISIBLE`
(aiguille tournée vers la surface, pointe n'atteignant pas la peau, entrée
sous la sonde, croisement hors champ, aiguille parallèle et décalée…).

Paramètres par défaut de `classify_needle` : `distance_tolerance = 3 mm`,
`angle_tolerance_degrees = 5°`, `probe_width = 40 mm`, `probe_length = 20 mm`,
`probe_safety_margin = 2 mm`, `surface_tolerance = 1 mm`.

## Utilisation

```python
import numpy as np
from src.classifier import classify_needle
from src.visualization import visualize_classification

result = classify_needle(
    origin_probe=np.array([0.0, -15.0, 0.0]),     # entrée sur le côté court de la sonde
    direction_probe=np.array([0.0, 0.5, 0.866]),
    insertion_length=40.0,
    field_width=40.0,
    field_depth=50.0,
)
print(result.visibility, result.reason)
visualize_classification(result)
```

La visualisation relit les dimensions du champ, de la sonde et la tolérance
dans `result` : la figure montre exactement le modèle utilisé pour classer.
L'axe `zS` est dessiné vers le bas ; `yS` est inversé en même temps pour que
la vue reste une rotation du repère direct (pas d'image en miroir).

## Changement de repère

Convention : `T_a_from_b` transforme un point exprimé dans `b` en un point
exprimé dans `a`.

```python
from src.transforms import relative_transform, transform_point, transform_direction

# poses fournies par estimatePose d'OpenCV : T_camera_from_marqueur
T_probe_from_needle = relative_transform(T_camera_from_probe, T_camera_from_needle)

origin_probe    = transform_point(T_probe_from_needle, origine_dans_repere_aiguille)
direction_probe = transform_direction(T_probe_from_needle, axe_dans_repere_aiguille,
                                      normalize_result=True)
```

`rotation_matrix_from_euler` construit `R = Rz @ Ry @ Rx` : rotations autour
des axes **fixes** (extrinsèques), appliquées dans l'ordre x, y, z.

## Limites connues du modèle

- La zone observée est une tranche d'épaisseur constante ; un vrai faisceau
  est plus fin près de la focale et s'évase en profondeur.
- L'aiguille est un segment sans épaisseur ; son diamètre n'est pas pris en
  compte.
- La sonde est un rectangle plat sur `zS = 0` (pas de courbure de contact).
- Un `IN_PLANE` indique que l'aiguille traverse le champ, pas que sa pointe
  y est : la profondeur de la pointe n'est pas testée.
