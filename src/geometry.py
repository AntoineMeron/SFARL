import numpy as np


# Dans le repère local de la sonde :
#
# xS : direction horizontale dans l'image
# yS : direction perpendiculaire au plan échographique
# zS : direction de profondeur
#
# Le plan échographique est donc yS = 0.
PROBE_PLANE_NORMAL = np.array([0.0, 1.0, 0.0])


def as_vector_3d(vector: np.ndarray, name: str) -> np.ndarray:
    """
    Convertit une donnée en vecteur NumPy de forme (3,).

    Parameters
    ----------
    vector:
        Donnée à convertir.

    name:
        Nom utilisé dans le message d'erreur.

    Returns
    -------
    np.ndarray
        Vecteur de forme (3,).

    Raises
    ------
    ValueError
        Si la donnée ne contient pas exactement trois coordonnées.
    """
    result = np.asarray(vector, dtype=float).reshape(-1)

    if result.shape != (3,):
        raise ValueError(
            f"{name} doit contenir exactement trois coordonnées."
        )

    return result


def normalize(vector: np.ndarray) -> np.ndarray:
    """
    Retourne une version normalisée d'un vecteur.

    Raises
    ------
    ValueError
        Si le vecteur est nul.
    """
    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if np.isclose(norm, 0.0):
        raise ValueError(
            "Impossible de normaliser un vecteur nul."
        )

    return vector / norm


def signed_distance_to_plane(
    point: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> float:
    """
    Calcule la distance signée entre un point et un plan.

    Le plan est défini par :

        plane_normal.T @ (X - plane_origin) = 0
    """
    point = as_vector_3d(point, "point")
    plane_origin = as_vector_3d(
        plane_origin,
        "plane_origin",
    )
    plane_normal = normalize(
        as_vector_3d(
            plane_normal,
            "plane_normal",
        )
    )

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
    """
    Calcule la distance géométrique entre un point et un plan.
    """
    return abs(
        signed_distance_to_plane(
            point=point,
            plane_origin=plane_origin,
            plane_normal=plane_normal,
        )
    )


def point_on_needle(
    origin: np.ndarray,
    direction: np.ndarray,
    distance: float,
) -> np.ndarray:
    """
    Calcule un point situé sur l'axe de l'aiguille.

    Le point est défini par :

        A(distance) = origin + distance * direction
    """
    origin = as_vector_3d(origin, "origin")
    direction = normalize(
        as_vector_3d(direction, "direction")
    )

    return origin + distance * direction


def needle_tip(
    origin: np.ndarray,
    direction: np.ndarray,
    insertion_length: float,
) -> np.ndarray:
    """
    Calcule la position de la pointe de l'aiguille.

    Parameters
    ----------
    origin:
        Point de départ du segment inséré.

    direction:
        Direction de l'aiguille.

    insertion_length:
        Longueur insérée.

    Returns
    -------
    np.ndarray
        Position 3D de la pointe.

    Raises
    ------
    ValueError
        Si la longueur est négative.
    """
    if insertion_length < 0:
        raise ValueError(
            "La longueur d'insertion ne peut pas être négative."
        )

    return point_on_needle(
        origin=origin,
        direction=direction,
        distance=insertion_length,
    )


def angle_with_plane(
    direction: np.ndarray,
    plane_normal: np.ndarray,
    degrees: bool = False,
) -> float:
    """
    Calcule l'angle aigu entre une direction et un plan.

    L'angle est compris entre 0 et 90 degrés :

    - 0 degré : direction parallèle au plan ;
    - 90 degrés : direction perpendiculaire au plan.

    Parameters
    ----------
    direction:
        Direction de l'aiguille.

    plane_normal:
        Normale au plan.

    degrees:
        Si True, retourne l'angle en degrés.
        Sinon, retourne l'angle en radians.
    """
    unit_direction = normalize(
        as_vector_3d(direction, "direction")
    )

    unit_normal = normalize(
        as_vector_3d(
            plane_normal,
            "plane_normal",
        )
    )

    normal_component = abs(
        np.dot(
            unit_direction,
            unit_normal,
        )
    )

    # Protection contre les erreurs numériques.
    normal_component = np.clip(
        normal_component,
        0.0,
        1.0,
    )

    angle_radians = np.arcsin(normal_component)

    if degrees:
        return float(np.degrees(angle_radians))

    return float(angle_radians)


def segment_plane_intersection(
    segment_origin: np.ndarray,
    segment_direction: np.ndarray,
    segment_length: float,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    numerical_tolerance: float = 1e-9,
) -> tuple[bool, np.ndarray | None, float | None]:
    """
    Calcule l'intersection entre un segment et un plan.

    Le segment est défini par :

        A(t) = segment_origin + t * segment_direction

    avec :

        0 <= t <= segment_length

    Returns
    -------
    tuple
        Trois éléments :

        - bool : True si le segment coupe le plan ;
        - np.ndarray | None : point d'intersection ;
        - float | None : distance t depuis l'origine du segment.

    Remarques
    ---------
    Si le segment est parallèle au plan, la fonction retourne
    False, même s'il se trouve entièrement dans le plan.

    Le cas d'une aiguille entièrement dans le plan est traité
    séparément par la classification IN_PLANE.
    """
    if segment_length < 0:
        raise ValueError(
            "La longueur du segment ne peut pas être négative."
        )

    segment_origin = as_vector_3d(
        segment_origin,
        "segment_origin",
    )

    segment_direction = normalize(
        as_vector_3d(
            segment_direction,
            "segment_direction",
        )
    )

    plane_origin = as_vector_3d(
        plane_origin,
        "plane_origin",
    )

    plane_normal = normalize(
        as_vector_3d(
            plane_normal,
            "plane_normal",
        )
    )

    denominator = float(
        np.dot(
            plane_normal,
            segment_direction,
        )
    )

    # Le segment est parallèle ou presque parallèle au plan.
    if abs(denominator) <= numerical_tolerance:
        return False, None, None

    signed_distance_origin = float(
        np.dot(
            plane_normal,
            segment_origin - plane_origin,
        )
    )

    intersection_parameter = (
        -signed_distance_origin / denominator
    )

    # L'intersection appartient à la droite mais pas au segment.
    if (
        intersection_parameter < -numerical_tolerance
        or intersection_parameter
        > segment_length + numerical_tolerance
    ):
        return False, None, None

    # Correction des très petites erreurs aux extrémités.
    intersection_parameter = float(
        np.clip(
            intersection_parameter,
            0.0,
            segment_length,
        )
    )

    intersection_point = (
        segment_origin
        + intersection_parameter * segment_direction
    )

    return (
        True,
        intersection_point,
        intersection_parameter,
    )


def point_is_in_ultrasound_field(
    point_probe: np.ndarray,
    field_width: float,
    field_depth: float,
    plane_tolerance: float,
) -> bool:
    """
    Vérifie si un point appartient au champ échographique.

    Le champ est modélisé par un pavé rectangulaire :

        -field_width / 2 <= xS <= field_width / 2
        abs(yS) <= plane_tolerance
        0 <= zS <= field_depth

    Parameters
    ----------
    point_probe:
        Point exprimé dans le repère de la sonde.

    field_width:
        Largeur du champ selon xS.

    field_depth:
        Profondeur maximale selon zS.

    plane_tolerance:
        Demi-épaisseur admise autour du plan yS = 0.
    """
    if field_width <= 0:
        raise ValueError(
            "La largeur du champ doit être strictement positive."
        )

    if field_depth <= 0:
        raise ValueError(
            "La profondeur du champ doit être strictement positive."
        )

    if plane_tolerance < 0:
        raise ValueError(
            "La tolérance au plan ne peut pas être négative."
        )

    point_probe = as_vector_3d(
        point_probe,
        "point_probe",
    )

    x_coordinate = point_probe[0]
    y_coordinate = point_probe[1]
    z_coordinate = point_probe[2]

    half_width = field_width / 2.0

    return bool(
        -half_width <= x_coordinate <= half_width
        and abs(y_coordinate) <= plane_tolerance
        and 0.0 <= z_coordinate <= field_depth
    )


def segment_intersects_field_xz(
    segment_start: np.ndarray,
    segment_end: np.ndarray,
    field_width: float,
    field_depth: float,
    numerical_tolerance: float = 1e-9,
) -> bool:
    """
    Vérifie si la projection du segment dans le plan xS-zS
    intersecte le rectangle représentant l'image.

    Cette fonction est utile pour une aiguille IN_PLANE.

    Elle détecte aussi le cas où les deux extrémités sont
    hors du champ, mais où la partie centrale traverse l'image.
    """
    if field_width <= 0:
        raise ValueError(
            "La largeur du champ doit être strictement positive."
        )

    if field_depth <= 0:
        raise ValueError(
            "La profondeur du champ doit être strictement positive."
        )

    start = as_vector_3d(
        segment_start,
        "segment_start",
    )

    end = as_vector_3d(
        segment_end,
        "segment_end",
    )

    x_min = -field_width / 2.0
    x_max = field_width / 2.0
    z_min = 0.0
    z_max = field_depth

    delta_x = end[0] - start[0]
    delta_z = end[2] - start[2]

    parameter_min = 0.0
    parameter_max = 1.0

    constraints = (
        (-delta_x, start[0] - x_min),
        (delta_x, x_max - start[0]),
        (-delta_z, start[2] - z_min),
        (delta_z, z_max - start[2]),
    )

    for coefficient, limit in constraints:
        if abs(coefficient) <= numerical_tolerance:
            if limit < 0:
                return False

            continue

        ratio = limit / coefficient

        if coefficient < 0:
            parameter_min = max(
                parameter_min,
                ratio,
            )
        else:
            parameter_max = min(
                parameter_max,
                ratio,
            )

        if parameter_min > parameter_max:
            return False

    return True


def entry_point_is_clear_of_probe(
    entry_point_probe: np.ndarray,
    probe_width: float,
    safety_margin: float = 0.0,
    surface_tolerance: float = 1.0,
) -> bool:
    """
    Vérifie que le point d'entrée n'est pas sous la sonde.

    La sonde est approximée par un rectangle centré sur xS = 0
    et posé sur la surface zS = 0.

    La zone interdite selon xS est :

        abs(xS) < probe_width / 2 + safety_margin

    La contrainte ne s'applique qu'aux points proches de la
    surface, c'est-à-dire lorsque abs(zS) <= surface_tolerance.

    Parameters
    ----------
    entry_point_probe:
        Point d'entrée dans le repère de la sonde.

    probe_width:
        Largeur physique de la sonde selon xS.

    safety_margin:
        Marge supplémentaire entre la sonde et l'entrée.

    surface_tolerance:
        Tolérance autour de la surface zS = 0.

    Returns
    -------
    bool
        True si le point d'entrée est compatible avec
        l'encombrement de la sonde.
    """
    if probe_width <= 0:
        raise ValueError(
            "La largeur de la sonde doit être positive."
        )

    if safety_margin < 0:
        raise ValueError(
            "La marge ne peut pas être négative."
        )

    if surface_tolerance < 0:
        raise ValueError(
            "La tolérance de surface ne peut pas être négative."
        )

    entry_point_probe = as_vector_3d(
        entry_point_probe,
        "entry_point_probe",
    )

    x_coordinate = entry_point_probe[0]
    z_coordinate = entry_point_probe[2]

    # Si le point n'est pas situé à la surface, le modèle
    # d'encombrement ne permet pas de valider l'insertion.
    if abs(z_coordinate) > surface_tolerance:
        return False

    forbidden_half_width = (
        probe_width / 2.0
        + safety_margin
    )

    return bool(
        abs(x_coordinate) >= forbidden_half_width
    )