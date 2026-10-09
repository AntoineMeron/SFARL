import numpy as np


PROBE_PLANE_NORMAL = np.array([0.0, 1.0, 0.0])


def normalize(vector: np.ndarray) -> np.ndarray:
    """
    Retourne une version normalisée d'un vecteur.

    Parameters
    ----------
    vector:
        Vecteur NumPy de dimension quelconque.

    Returns
    -------
    np.ndarray
        Vecteur de norme 1.

    Raises
    ------
    ValueError
        Si le vecteur est nul.
    """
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
    """
    Calcule la distance signée entre un point et un plan.

    Le plan est défini par :
        normal.T @ (X - origin) = 0

    Une distance positive signifie que le point est du côté
    indiqué par la normale. Une distance négative signifie
    qu'il est de l'autre côté.
    """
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

def needle_tip(origin: np.ndarray, direction: np.ndarray, insertion_length: float) -> np.ndarray:
    """
    Calcule la position de la pointe d'une aiguille.

    Parameters
    ----------
    origin:
        Point d'entrée de l'aiguille, de forme (3,).

    direction:
        Direction de l'aiguille, de forme (3,).
        La fonction normalise automatiquement cette direction.

    insertion_length:
        Longueur insérée. Elle doit être positive ou nulle.

    Returns
    -------
    np.ndarray
        Position 3D de la pointe.

    Raises
    ------
    ValueError
        Si la longueur insérée est négative ou si la direction
        est un vecteur nul.
    """
    origin = np.asarray(origin, dtype=float)
    direction = normalize(direction)

    if insertion_length < 0:
        raise ValueError(
            "La longueur d'insertion ne peut pas être négative."
        )

    return origin + insertion_length * direction


def point_on_needle(origin: np.ndarray, direction: np.ndarray, distance: float) -> np.ndarray:
    """
    Calcule un point situé sur l'axe de l'aiguille.

    Parameters
    ----------
    origin:
        Origine du segment représentant l'aiguille.

    direction:
        Direction de l'aiguille.

    distance:
        Distance entre l'origine et le point recherché.

    Returns
    -------
    np.ndarray
        Position 3D du point.
    """
    origin = np.asarray(origin, dtype=float)
    direction = normalize(direction)

    return origin + distance * direction