# Simulation d'une aiguille dans un plan échographique

## Présentation du projet

Ce projet a pour objectif de simuler le positionnement d'une aiguille par rapport au plan d'imagerie d'une sonde échographique fictive, dans le contexte d'un fantôme biomédical destiné à l'apprentissage de l'anesthésie loco-régionale.

À terme, les positions et les orientations de la sonde et de l'aiguille seront récupérées à l'aide de marqueurs ArUco. Ces poses permettront de déterminer automatiquement si l'aiguille est :

- **IN_PLANE** : l'aiguille est alignée avec le plan échographique ;
- **OUT_OF_PLANE** : l'aiguille traverse le plan sans y être alignée ;
- **NON_VISIBLE** : l'aiguille ne coupe pas la zone observée par la sonde.

Le développement est volontairement progressif. La première étape consiste à valider les calculs géométriques indépendamment de la caméra, des marqueurs ArUco et du matériel réel.

> **Attention**
>
> Ce projet est un outil de simulation et d'apprentissage. Il ne constitue pas un dispositif médical et ne doit pas être utilisé seul pour guider un geste sur une personne.

---

## État actuel du projet

La première brique mathématique est en cours de validation : le calcul de la distance entre un point et le plan échographique.

Pour l'instant, le projet permet de :

- définir le repère local de la sonde ;
- représenter le plan échographique par l'équation `yS = 0` ;
- normaliser un vecteur ;
- calculer la distance signée d'un point au plan ;
- calculer la distance géométrique d'un point au plan ;
- distinguer les deux côtés du plan grâce au signe de la distance ;
- valider ces calculs avec des tests unitaires `pytest`.

La caméra, les marqueurs ArUco et les matrices de pose homogènes seront ajoutés dans des étapes ultérieures.

---

## Convention géométrique

### Repère local de la sonde

Les calculs initiaux sont effectués directement dans le repère local de la sonde.

Les axes sont définis de la manière suivante :

- `xS` : direction horizontale dans l'image échographique ;
- `yS` : direction perpendiculaire au plan échographique ;
- `zS` : direction de profondeur dans le fantôme.

Le plan échographique est donc le plan formé par les axes `xS` et `zS` :

```text
Plan échographique : yS = 0
```

Sa normale unitaire est orientée selon l'axe `yS` :

```text
nS = [0, 1, 0]
```

### Représentation simplifiée

```text
Vue du plan échographique xS-zS

                       Sonde
                +----------------+
                |                |
                +----------------+

        point d'entrée
              o  \           zS : profondeur
                  \                |
                   \               v
                    \----> pointe

xS -------------------------------------------------->

La direction yS est perpendiculaire à cette vue.
```

---

## Comprendre la notion « in-plane »

Une aiguille **in-plane** ne doit pas obligatoirement être verticale.

Elle peut être inclinée dans le plan échographique, à condition de ne pas posséder de composante significative selon `yS`.

Sa direction dans le repère de la sonde peut s'écrire :

```text
uA,S = [ux, 0, uz]
```

La composante centrale est nulle :

```text
uy = 0
```

L'aiguille peut ainsi entrer sur le côté de la sonde et avancer en biais sous celle-ci. Elle évolue selon `xS` et `zS`, tout en restant dans le plan `yS = 0`.

Exemple de direction inclinée dans le plan :

```text
uA,S = [0.707, 0, 0.707]
```

Cette direction correspond à un déplacement :

- horizontal selon `xS` ;
- nul selon `yS` ;
- en profondeur selon `zS`.

### Prise en compte de l'encombrement de la sonde

La sonde occupe une zone physique à la surface du fantôme. Le point d'entrée de l'aiguille ne doit donc pas être placé sous la sonde.

Pour une sonde de largeur `WS`, la zone occupée à la surface peut être approximée par :

```text
-WS / 2 <= xS <= WS / 2
zS = 0
```

Le point d'entrée devra être situé en dehors de cette zone, avec une éventuelle marge de sécurité `m` :

```text
abs(x_entree) >= WS / 2 + m
```

Cette contrainte physique sera ajoutée après la validation des fonctions géométriques fondamentales.

---

## Distance d'un point au plan échographique

Soit un point exprimé dans le repère de la sonde :

```text
XS = [xS, yS, zS]
```

Puisque le plan échographique est `yS = 0`, la distance signée au plan correspond directement à la deuxième coordonnée :

```text
d = yS
```

La distance géométrique, toujours positive ou nulle, vaut :

```text
D = abs(yS)
```

### Interprétation du signe

- `yS = 0` : le point est exactement dans le plan ;
- `yS > 0` : le point se trouve du côté positif de la normale ;
- `yS < 0` : le point se trouve du côté négatif de la normale ;
- `abs(yS)` : distance réelle entre le point et le plan.

Les expressions « au-dessus » et « en dessous » sont évitées, car elles deviennent ambiguës lorsque la sonde est inclinée. On parle plutôt de côté positif et de côté négatif de la normale.

### Formule générale

Dans un repère quelconque, un plan passant par un point `OS` et possédant une normale unitaire `n` est défini par :

```text
n.T @ (X - OS) = 0
```

La distance signée d'un point `X` au plan est :

```text
d = n.T @ (X - OS)
```

La distance géométrique est :

```text
D = abs(n.T @ (X - OS))
```

Dans le repère local de la sonde :

```text
OS = [0, 0, 0]
n  = [0, 1, 0]
```

La formule générale se simplifie alors en :

```text
d = yS
```

La distance selon la normale et la coordonnée `yS` représentent donc exactement la même information dans le repère de la sonde.

---

## Pourquoi conserver une fonction générale ?

Pour les premiers tests, lire directement `point_probe[1]` serait suffisant.

La formule générale est néanmoins conservée, car elle fonctionnera également lorsque :

- la sonde sera inclinée ;
- le plan ne passera plus par l'origine du repère global ;
- les points seront exprimés dans le repère de la caméra ou du fantôme ;
- les poses proviendront des marqueurs ArUco.

Lors des étapes suivantes, les points seront transformés dans le repère de la sonde. Une fois cette transformation réalisée, la composante `yS` pourra de nouveau être utilisée directement.

---

## Structure actuelle du projet

```text
simulation_aiguille/
|
|-- src/
|   |-- __init__.py
|   `-- geometry.py
|
|-- tests/
|   |-- __init__.py
|   `-- test_geometry.py
|
|-- pytest.ini
`-- README.md
```

---

## Installation

### 1. Créer le dossier du projet

```bash
mkdir simulation_aiguille
cd simulation_aiguille
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 3. Activer l'environnement virtuel

#### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

#### Linux ou macOS

```bash
source .venv/bin/activate
```

### 4. Installer les dépendances

```bash
python -m pip install numpy pytest
```

OpenCV n'est pas encore nécessaire. La première partie du projet teste uniquement les calculs géométriques.

---

## Implémentation actuelle

### Fichier `src/geometry.py`

```python
import numpy as np


PROBE_PLANE_NORMAL = np.array([0.0, 1.0, 0.0])


def normalize(vector: np.ndarray) -> np.ndarray:
    """Retourne une version normalisée d'un vecteur."""
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)

    if np.isclose(norm, 0.0):
        raise ValueError("Impossible de normaliser un vecteur nul.")

    return vector / norm


def signed_distance_to_plane(
    point: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> float:
    """Calcule la distance signée entre un point et un plan."""
    point = np.asarray(point, dtype=float)
    plane_origin = np.asarray(plane_origin, dtype=float)
    plane_normal = normalize(plane_normal)

    return float(
        np.dot(
            plane_normal,
            point - plane_origin,
        )
    )


def distance_to_plane(
    point: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> float:
    """Calcule la distance géométrique entre un point et un plan."""
    return abs(
        signed_distance_to_plane(
            point=point,
            plane_origin=plane_origin,
            plane_normal=plane_normal,
        )
    )
```

---

## Tests unitaires actuels

### Fichier `tests/test_geometry.py`

```python
import numpy as np
import pytest

from src.geometry import (
    PROBE_PLANE_NORMAL,
    distance_to_plane,
    normalize,
    signed_distance_to_plane,
)


def test_normalize_vector():
    vector = np.array([0.0, 3.0, 4.0])
    result = normalize(vector)
    expected = np.array([0.0, 0.6, 0.8])

    np.testing.assert_allclose(result, expected, atol=1e-9)
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_normalize_zero_vector_raises_error():
    vector = np.array([0.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        normalize(vector)


def test_point_exactly_in_probe_plane():
    plane_origin = np.array([0.0, 0.0, 0.0])
    point = np.array([20.0, 0.0, 40.0])

    distance = distance_to_plane(
        point=point,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert distance == pytest.approx(0.0)


def test_point_five_millimeters_from_plane():
    plane_origin = np.array([0.0, 0.0, 0.0])
    point = np.array([20.0, 5.0, 40.0])

    distance = distance_to_plane(
        point=point,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert distance == pytest.approx(5.0)


def test_signed_distance_changes_side():
    plane_origin = np.array([0.0, 0.0, 0.0])
    point_positive = np.array([0.0, 5.0, 20.0])
    point_negative = np.array([0.0, -5.0, 20.0])

    distance_positive = signed_distance_to_plane(
        point=point_positive,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    distance_negative = signed_distance_to_plane(
        point=point_negative,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert distance_positive == pytest.approx(5.0)
    assert distance_negative == pytest.approx(-5.0)
```

### Configuration `pytest.ini`

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_functions = test_*
```

### Lancer les tests

Depuis la racine du projet :

```bash
python -m pytest -v
```

Résultat attendu :

```text
tests/test_geometry.py::test_normalize_vector PASSED
tests/test_geometry.py::test_normalize_zero_vector_raises_error PASSED
tests/test_geometry.py::test_point_exactly_in_probe_plane PASSED
tests/test_geometry.py::test_point_five_millimeters_from_plane PASSED
tests/test_geometry.py::test_signed_distance_changes_side PASSED

5 passed
```

---

## Exemple numérique

Considérons le point suivant, exprimé en millimètres dans le repère de la sonde :

```text
XS = [20, 5, 40]
```

La coordonnée hors-plan vaut :

```text
yS = 5 mm
```

La distance signée est donc :

```text
d = +5 mm
```

La distance géométrique vaut :

```text
D = 5 mm
```

Le point se situe à 5 mm du plan échographique, du côté positif de la normale.

Pour le point :

```text
XS = [20, -5, 40]
```

la distance signée vaut `-5 mm`, mais la distance géométrique reste égale à `5 mm`.

---

## Utilité de la distance signée pour l'aiguille

Le signe sera utile lorsque l'aiguille sera représentée par un segment.

Si le début et la pointe de l'aiguille possèdent des distances signées de signes opposés :

```text
d_debut > 0
d_pointe < 0
```

alors le segment traverse nécessairement le plan échographique.

Cela permettra d'identifier un cas **OUT_OF_PLANE**.

Si le début et la pointe restent tous les deux très proches de zéro et que la direction de l'aiguille est presque parallèle au plan, l'aiguille pourra être classée **IN_PLANE**.

---

## Prochaine étape

La prochaine étape consiste à représenter l'aiguille comme un segment :

```text
A(t) = OA + t * uA
avec 0 <= t <= L
```

avec :

- `OA` : point d'entrée ou origine du segment ;
- `uA` : direction unitaire de l'aiguille ;
- `L` : profondeur ou longueur insérée ;
- `PA = OA + L * uA` : position de la pointe.

Les prochaines fonctions devront permettre de :

1. calculer la pointe de l'aiguille ;
2. calculer la distance du point d'entrée au plan ;
3. calculer la distance de la pointe au plan ;
4. calculer l'angle entre l'aiguille et le plan ;
5. déterminer si le segment intersecte le plan ;
6. vérifier si le point d'entrée se trouve en dehors de la zone occupée par la sonde ;
7. vérifier si le segment se trouve dans les limites du champ échographique ;
8. classer le segment en `IN_PLANE`, `OUT_OF_PLANE` ou `NON_VISIBLE`.

---

## Feuille de route

### Étape 1 - Géométrie pure

- [x] Définir le repère local de la sonde
- [x] Définir le plan échographique `yS = 0`
- [x] Normaliser un vecteur
- [x] Calculer une distance signée au plan
- [x] Calculer une distance géométrique au plan
- [x] Tester les deux côtés du plan
- [x] Représenter l'aiguille comme un segment
- [x] Calculer la pointe de l'aiguille
- [x] Calculer l'angle hors-plan
- [x] Calculer l'intersection segment-plan
- [x] Modéliser l'encombrement de la sonde
- [x] Vérifier les limites du champ
- [x] Implémenter la classification

### Étape 2 - Visualisation

- [ ] Afficher la sonde et son plan
- [ ] Afficher le segment représentant l'aiguille
- [ ] Afficher la pointe et le point d'intersection
- [ ] Ajouter une visualisation 3D interactive

### Étape 3 - Poses et images synthétiques

- [ ] Introduire les matrices homogènes 4 x 4
- [ ] Transformer les objets entre les différents repères
- [ ] Générer des poses connues
- [ ] Générer des images ArUco synthétiques
- [ ] Comparer la pose estimée à la vérité terrain

### Étape 4 - Chaîne réelle

- [ ] Calibrer la caméra
- [ ] Détecter les marqueurs ArUco
- [ ] Estimer les poses de la sonde et de l'aiguille
- [ ] Appliquer les calibrations marqueur-outil
- [ ] Exécuter la classification en temps réel
- [ ] Associer la pose à une image échographique simulée

---

## Principe d'architecture

La logique géométrique doit rester indépendante de la source des poses.

```text
Poses construites manuellement
             |
             v
      Fonctions géométriques
             |
             v
        Classification
```

Plus tard :

```text
Images synthétiques ou caméra réelle
             |
             v
      Détection des marqueurs
             |
             v
        Estimation des poses
             |
             v
      Fonctions géométriques
             |
             v
        Classification
```

Cette séparation permettra de modifier la caméra ou la méthode de détection sans réécrire les calculs mathématiques.

---

## Technologies prévues

- **Python** : langage principal ;
- **NumPy** : calcul vectoriel et matriciel ;
- **pytest** : tests unitaires ;
- **Matplotlib ou Plotly** : visualisation 3D ;
- **OpenCV** : détection ArUco, estimation de pose et génération d'images synthétiques.

---

## Résumé mathématique

Dans le repère local de la sonde :

```text
Plan échographique : yS = 0
Normale du plan    : nS = [0, 1, 0]
Point              : XS = [xS, yS, zS]
Distance signée    : d = yS
Distance réelle    : D = abs(yS)
```

Pour une aiguille in-plane idéale :

```text
Point d'entrée : y_entree = 0
Direction      : uy = 0
```

L'aiguille peut être inclinée selon `xS` et `zS`. Elle n'a pas besoin d'être verticale.

---

## Auteur

Projet de simulation biomédicale développé progressivement dans le cadre de l'étude du positionnement d'une aiguille par rapport à un plan échographique.
