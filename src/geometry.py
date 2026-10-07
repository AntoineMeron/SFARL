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