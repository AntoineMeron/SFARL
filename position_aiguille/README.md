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

L'aiguille est décrite par un **point de référence** `OA` de son axe (marqueur,
moyeu, point déjà enfoncé… pas forcément sur la peau), sa direction unitaire
`u` (vers la pointe) et sa **longueur insérée** `L`, mesurée depuis la peau.

Le **point d'entrée cutané** `E` est l'intersection de l'axe avec `zS = 0` :

```
t_E = -OA_z / u_z          E = OA + t_E·u
```

Le segment réellement inséré va de `E` à la pointe :

```
A(t) = E + t·u,   0 <= t <= L        pointe = E + L·u
```

`L` n'est donc **pas** la distance entre `OA` et la pointe. Exemple : moyeu à
10 mm au-dessus de la peau, axe à 45°, `L = 80` : la pointe est à 80 mm de la
peau le long de l'axe (et à 94 mm du moyeu).

Si `|OA_z| <= surface_tolerance`, `OA` est pris tel quel comme entrée (évite
qu'une petite erreur sur `zS` déplace l'entrée de plusieurs centimètres pour
une aiguille rasante). Si l'axe est parallèle à la surface et à distance de
celle-ci, il n'y a pas d'entrée : le segment est compté depuis `OA` et
l'aiguille est `NON_VISIBLE`.

Si ton système fournit directement la pointe (géométrie marqueur → pointe),
`L` se déduit de `|pointe − E|`.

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

L'aiguille doit s'enfoncer dans le fantôme (`u_z > 0`) et avoir un point
d'entrée (axe non parallèle à la surface). Sinon elle est `NON_VISIBLE`.

## Classification

Une fois les conditions de pénétration et d'empreinte satisfaites :

| Classe | Critères |
|--------|----------|
| `IN_PLANE` | début du segment inséré (entrée) **et** pointe à `|yS| <= distance_tolerance`, angle hors-plan `<= angle_tolerance_degrees`, segment touchant la zone observée |
| `OUT_OF_PLANE` | segment touchant la zone observée, sans être `IN_PLANE` (il peut traverser `yS = 0` ou s'arrêter dans la tranche) |
| `NON_VISIBLE` | tout le reste |

Le champ `reason` du résultat indique la première cause d'un `NON_VISIBLE`
(aiguille tournée vers la surface, entrée sous la sonde, croisement hors champ, aiguille parallèle et décalée…).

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
    insertion_length=40.0,                        # longueur insérée depuis la peau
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
