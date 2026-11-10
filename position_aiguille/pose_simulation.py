import numpy as np

from src.classifier import classify_needle
from src.transforms import (
    make_transform,
    relative_transform,
    rotation_matrix_from_euler,
    transform_direction,
)


# ---------------------------------------------------------
# Pose de la sonde dans le repère du fantôme
# ---------------------------------------------------------

probe_rotation = rotation_matrix_from_euler(
    angle_x_radians=np.deg2rad(10.0),
    angle_y_radians=np.deg2rad(0.0),
    angle_z_radians=np.deg2rad(15.0),
)

transform_phantom_from_probe = make_transform(
    rotation=probe_rotation,
    translation=np.array([
        100.0,
        50.0,
        0.0,
    ]),
)


# ---------------------------------------------------------
# Pose de l'aiguille dans le repère du fantôme
# ---------------------------------------------------------

needle_rotation = rotation_matrix_from_euler(
    angle_x_radians=np.deg2rad(0.0),
    angle_y_radians=np.deg2rad(45.0),
    angle_z_radians=np.deg2rad(15.0),
)

transform_phantom_from_needle = make_transform(
    rotation=needle_rotation,
    translation=np.array([
        70.0,
        50.0,
        0.0,
    ]),
)


# ---------------------------------------------------------
# Pose relative : aiguille exprimée dans le repère sonde
# ---------------------------------------------------------

transform_probe_from_needle = relative_transform(
    transform_world_from_reference=(
        transform_phantom_from_probe
    ),
    transform_world_from_object=(
        transform_phantom_from_needle
    ),
)

needle_origin_probe = transform_probe_from_needle[
    :3,
    3,
]

# On suppose que l'axe local de l'aiguille est son axe z.
needle_local_axis = np.array([
    0.0,
    0.0,
    1.0,
])

needle_direction_probe = transform_direction(
    transform=transform_probe_from_needle,
    direction=needle_local_axis,
    normalize_result=True,
)


print("Origine aiguille dans le repère sonde :")
print(needle_origin_probe)

print()
print("Direction aiguille dans le repère sonde :")
print(needle_direction_probe)


# ---------------------------------------------------------
# Classification
# ---------------------------------------------------------

result = classify_needle(
    origin_probe=needle_origin_probe,
    direction_probe=needle_direction_probe,
    insertion_length=50.0,
    field_width=80.0,
    field_depth=60.0,
    distance_tolerance=3.0,
    angle_tolerance_degrees=5.0,
    probe_width=40.0,

    # Les poses choisies sont uniquement un exemple
    # mathématique. On désactive temporairement cette
    # contrainte si l'origine calculée n'est pas exactement
    # sur la surface zS = 0.
    enforce_probe_clearance=False,
)

print()
print("Classification :", result.visibility.value)
print("Raison :", result.reason)
print(
    "Angle hors-plan :",
    result.out_of_plane_angle_degrees,
    "degrés",
)