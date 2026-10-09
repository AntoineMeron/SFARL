import numpy as np

from src.classifier import classify_needle


def display_result(name, result):
    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print("Classification :", result.visibility.value)
    print("Raison :", result.reason)

    print("Origine :", result.origin)
    print("Pointe :", result.tip)
    print("Direction normalisée :", result.direction)

    print(
        "Distance signée de l'origine :",
        result.origin_signed_distance,
        "mm",
    )

    print(
        "Distance signée de la pointe :",
        result.tip_signed_distance,
        "mm",
    )

    print(
        "Angle hors-plan :",
        result.out_of_plane_angle_degrees,
        "degrés",
    )

    print(
        "Entrée libre par rapport à la sonde :",
        result.entry_is_clear,
    )

    if result.intersection_point is not None:
        print(
            "Point d'intersection :",
            result.intersection_point,
        )

        print(
            "Distance jusqu'à l'intersection :",
            result.intersection_distance,
            "mm",
        )


# Dimensions utilisées pour les exemples.
FIELD_WIDTH = 80.0
FIELD_DEPTH = 60.0
PROBE_WIDTH = 40.0


# ---------------------------------------------------------
# Cas 1 : aiguille IN_PLANE
# ---------------------------------------------------------

result_in_plane = classify_needle(
    origin_probe=np.array([
        -30.0,
        0.0,
        0.0,
    ]),
    direction_probe=np.array([
        1.0,
        0.0,
        1.0,
    ]),
    insertion_length=50.0,
    field_width=FIELD_WIDTH,
    field_depth=FIELD_DEPTH,
    distance_tolerance=3.0,
    angle_tolerance_degrees=5.0,
    probe_width=PROBE_WIDTH,
    probe_safety_margin=2.0,
)

display_result(
    "CAS 1 : aiguille IN_PLANE",
    result_in_plane,
)


# ---------------------------------------------------------
# Cas 2 : aiguille OUT_OF_PLANE
# ---------------------------------------------------------

result_out_of_plane = classify_needle(
    origin_probe=np.array([
        0.0,
        20.0,
        20.0,
    ]),
    direction_probe=np.array([
        0.0,
        -1.0,
        0.2,
    ]),
    insertion_length=45.0,
    field_width=FIELD_WIDTH,
    field_depth=FIELD_DEPTH,
    distance_tolerance=3.0,
    angle_tolerance_degrees=5.0,
    probe_width=PROBE_WIDTH,
    probe_safety_margin=2.0,

    # Pour cet exemple purement géométrique, l'origine
    # n'est pas située à la surface. On désactive donc
    # temporairement la contrainte d'encombrement.
    enforce_probe_clearance=False,
)

display_result(
    "CAS 2 : aiguille OUT_OF_PLANE",
    result_out_of_plane,
)


# ---------------------------------------------------------
# Cas 3 : aiguille parallèle, mais décalée
# ---------------------------------------------------------

result_shifted = classify_needle(
    origin_probe=np.array([
        -30.0,
        10.0,
        0.0,
    ]),
    direction_probe=np.array([
        1.0,
        0.0,
        1.0,
    ]),
    insertion_length=50.0,
    field_width=FIELD_WIDTH,
    field_depth=FIELD_DEPTH,
    distance_tolerance=3.0,
    angle_tolerance_degrees=5.0,
    probe_width=PROBE_WIDTH,
    probe_safety_margin=2.0,
)

display_result(
    "CAS 3 : aiguille parallèle mais décalée",
    result_shifted,
)


# ---------------------------------------------------------
# Cas 4 : point d'entrée sous la sonde
# ---------------------------------------------------------

result_blocked = classify_needle(
    origin_probe=np.array([
        0.0,
        0.0,
        0.0,
    ]),
    direction_probe=np.array([
        1.0,
        0.0,
        1.0,
    ]),
    insertion_length=40.0,
    field_width=FIELD_WIDTH,
    field_depth=FIELD_DEPTH,
    distance_tolerance=3.0,
    angle_tolerance_degrees=5.0,
    probe_width=PROBE_WIDTH,
    probe_safety_margin=2.0,
)

display_result(
    "CAS 4 : point d'entrée sous la sonde",
    result_blocked,
)