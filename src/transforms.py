import numpy as np

from src.geometry import as_vector_3d, normalize


def rotation_matrix_x(angle_radians: float) -> np.ndarray:
    """
    Crée une matrice de rotation autour de l'axe x.

    Parameters
    ----------
    angle_radians:
        Angle en radians.

    Returns
    -------
    np.ndarray
        Matrice de rotation 3 x 3.
    """
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)

    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, cosine, -sine],
        [0.0, sine, cosine],
    ])


def rotation_matrix_y(angle_radians: float) -> np.ndarray:
    """
    Crée une matrice de rotation autour de l'axe y.
    """
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)

    return np.array([
        [cosine, 0.0, sine],
        [0.0, 1.0, 0.0],
        [-sine, 0.0, cosine],
    ])


def rotation_matrix_z(angle_radians: float) -> np.ndarray:
    """
    Crée une matrice de rotation autour de l'axe z.
    """
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)

    return np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def rotation_matrix_from_euler(
    angle_x_radians: float,
    angle_y_radians: float,
    angle_z_radians: float,
) -> np.ndarray:
    """
    Construit une rotation à partir de trois angles.

    Convention utilisée :

        R = Rz @ Ry @ Rx

    Appliquée à un vecteur, cette matrice effectue d'abord la
    rotation autour de l'axe x, puis autour de y, puis autour de z.
    Les trois axes sont ceux du repère FIXE (rotations
    extrinsèques) : ce ne sont pas des rotations successives
    autour des axes du repère déjà tourné (intrinsèques). Les
    rotations intrinsèques x, y', z'' correspondraient à
    Rx @ Ry @ Rz.

    Attention
    ---------
    L'ordre des rotations est important. Une autre convention
    produirait une matrice différente.
    """
    rotation_x = rotation_matrix_x(angle_x_radians)
    rotation_y = rotation_matrix_y(angle_y_radians)
    rotation_z = rotation_matrix_z(angle_z_radians)

    return rotation_z @ rotation_y @ rotation_x


def validate_rotation_matrix(
    rotation: np.ndarray,
    tolerance: float = 1e-9,
) -> None:
    """
    Vérifie qu'une matrice est une rotation 3D valide.

    Une matrice de rotation doit vérifier :

        R.T @ R = I
        det(R) = 1

    Raises
    ------
    ValueError
        Si la matrice n'est pas une rotation valide.
    """
    rotation = np.asarray(rotation, dtype=float)

    if rotation.shape != (3, 3):
        raise ValueError(
            "La matrice de rotation doit être de forme (3, 3)."
        )

    identity = np.eye(3)

    if not np.allclose(
        rotation.T @ rotation,
        identity,
        atol=tolerance,
    ):
        raise ValueError(
            "La matrice n'est pas orthogonale."
        )

    determinant = np.linalg.det(rotation)

    if not np.isclose(
        determinant,
        1.0,
        atol=tolerance,
    ):
        raise ValueError(
            "Le déterminant de la rotation doit valoir 1."
        )


def make_transform(
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Construit une transformation homogène 4 x 4.

    Parameters
    ----------
    rotation:
        Matrice de rotation 3 x 3.
        Si aucune rotation n'est fournie, utilise l'identité.

    translation:
        Vecteur de translation de forme (3,).
        Si aucune translation n'est fournie, utilise zéro.
    """
    if rotation is None:
        rotation = np.eye(3)
    else:
        rotation = np.asarray(rotation, dtype=float)
        validate_rotation_matrix(rotation)

    if translation is None:
        translation = np.zeros(3)
    else:
        translation = as_vector_3d(
            translation,
            "translation",
        )

    transform = np.eye(4)

    transform[:3, :3] = rotation
    transform[:3, 3] = translation

    return transform


def validate_transform(
    transform: np.ndarray,
    tolerance: float = 1e-9,
) -> None:
    """
    Vérifie qu'une matrice est une transformation homogène.

    La dernière ligne doit être :

        [0, 0, 0, 1]
    """
    transform = np.asarray(transform, dtype=float)

    if transform.shape != (4, 4):
        raise ValueError(
            "La transformation doit être de forme (4, 4)."
        )

    validate_rotation_matrix(
        transform[:3, :3],
        tolerance=tolerance,
    )

    expected_last_row = np.array([
        0.0,
        0.0,
        0.0,
        1.0,
    ])

    if not np.allclose(
        transform[3, :],
        expected_last_row,
        atol=tolerance,
    ):
        raise ValueError(
            "La dernière ligne doit être [0, 0, 0, 1]."
        )


def transform_point(
    transform: np.ndarray,
    point: np.ndarray,
) -> np.ndarray:
    """
    Applique une transformation homogène à un point 3D.

    La rotation et la translation sont appliquées.
    """
    validate_transform(transform)

    point = as_vector_3d(
        point,
        "point",
    )

    homogeneous_point = np.append(
        point,
        1.0,
    )

    transformed_point = (
        transform @ homogeneous_point
    )

    return transformed_point[:3]


def transform_direction(
    transform: np.ndarray,
    direction: np.ndarray,
    normalize_result: bool = False,
) -> np.ndarray:
    """
    Transforme une direction 3D.

    Seule la rotation est appliquée. La translation n'a aucun
    effet sur une direction.

    Parameters
    ----------
    normalize_result:
        Si True, retourne une direction de norme 1.
    """
    validate_transform(transform)

    direction = as_vector_3d(
        direction,
        "direction",
    )

    rotation = transform[:3, :3]

    transformed_direction = (
        rotation @ direction
    )

    if normalize_result:
        return normalize(transformed_direction)

    return transformed_direction


def inverse_transform(
    transform: np.ndarray,
) -> np.ndarray:
    """
    Calcule efficacement l'inverse d'une transformation rigide.

    Pour :

        T = [R, t]
            [0, 1]

    l'inverse vaut :

        T^-1 = [R.T, -R.T @ t]
               [0,          1]
    """
    validate_transform(transform)

    rotation = transform[:3, :3]
    translation = transform[:3, 3]

    inverse = np.eye(4)

    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = (
        -rotation.T @ translation
    )

    return inverse


def relative_transform(
    transform_world_from_reference: np.ndarray,
    transform_world_from_object: np.ndarray,
) -> np.ndarray:
    """
    Calcule la pose d'un objet par rapport à un repère.

    Parameters
    ----------
    transform_world_from_reference:
        Pose du repère de référence dans le monde.

        Exemple :
            T_fantome_from_sonde

    transform_world_from_object:
        Pose de l'objet dans le monde.

        Exemple :
            T_fantome_from_aiguille

    Returns
    -------
    np.ndarray
        Pose de l'objet dans le repère de référence.

        Exemple :
            T_sonde_from_aiguille
    """
    validate_transform(
        transform_world_from_reference
    )

    validate_transform(
        transform_world_from_object
    )

    transform_reference_from_world = (
        inverse_transform(
            transform_world_from_reference
        )
    )

    return (
        transform_reference_from_world
        @ transform_world_from_object
    )


def extract_rotation(
    transform: np.ndarray,
) -> np.ndarray:
    """
    Extrait la rotation 3 x 3 d'une transformation.
    """
    validate_transform(transform)

    return transform[:3, :3].copy()


def extract_translation(
    transform: np.ndarray,
) -> np.ndarray:
    """
    Extrait la translation d'une transformation.
    """
    validate_transform(transform)

    return transform[:3, 3].copy()