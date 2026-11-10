import numpy as np
import pytest

from src.classifier import (
    NeedleVisibility,
    classify_needle,
)


# Dimensions communes utilisées dans les tests.
FIELD_WIDTH = 80.0
FIELD_DEPTH = 60.0
PROBE_WIDTH = 40.0

# Tolérances de classification.
DISTANCE_TOLERANCE = 3.0
ANGLE_TOLERANCE_DEGREES = 5.0


def test_in_plane_needle_is_classified_in_plane():
    """
    L'aiguille entre sur le côté de la sonde et reste
    entièrement dans le plan yS = 0.
    """
    origin = np.array([
        -30.0,
        0.0,
        0.0,
    ])

    direction = np.array([
        1.0,
        0.0,
        1.0,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=50.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        probe_safety_margin=2.0,
    )

    assert result.visibility is NeedleVisibility.IN_PLANE

    assert result.origin_signed_distance == pytest.approx(
        0.0
    )

    assert result.tip_signed_distance == pytest.approx(
        0.0
    )

    assert (
        result.out_of_plane_angle_degrees
        == pytest.approx(0.0)
    )

    assert result.entry_is_clear is True
    assert result.segment_intersects_field is True
    assert result.intersection_point is None


def test_parallel_shifted_needle_is_non_visible():
    """
    L'aiguille est parallèle au plan, mais elle est
    constamment décalée de 10 mm selon yS.

    Avec une tolérance de 3 mm, elle ne doit pas être visible.
    """
    origin = np.array([
        -30.0,
        10.0,
        0.0,
    ])

    direction = np.array([
        1.0,
        0.0,
        1.0,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=50.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        probe_safety_margin=2.0,
    )

    assert (
        result.visibility
        is NeedleVisibility.NON_VISIBLE
    )

    assert result.origin_signed_distance == pytest.approx(
        10.0
    )

    assert result.tip_signed_distance == pytest.approx(
        10.0
    )

    assert (
        result.out_of_plane_angle_degrees
        == pytest.approx(0.0)
    )

    assert result.intersection_point is None

    assert "décalée" in result.reason.lower()


def test_needle_crossing_plane_is_out_of_plane():
    """
    L'aiguille commence du côté positif de yS et se dirige
    vers le côté négatif.

    Le segment traverse donc le plan yS = 0.
    """
    origin = np.array([
        0.0,
        20.0,
        20.0,
    ])

    direction = np.array([
        0.0,
        -1.0,
        0.2,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=45.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        probe_safety_margin=2.0,

        # L'origine de cet exemple n'est pas située à la
        # surface zS = 0. La contrainte d'encombrement de
        # la sonde est désactivée pour isoler le test
        # d'intersection segment-plan.
        enforce_probe_clearance=False,
    )

    assert (
        result.visibility
        is NeedleVisibility.OUT_OF_PLANE
    )

    assert result.origin_signed_distance > 0.0
    assert result.tip_signed_distance < 0.0

    assert result.intersection_point is not None
    assert result.intersection_distance is not None

    # Le point d'intersection doit appartenir au plan yS = 0.
    assert result.intersection_point[1] == pytest.approx(
        0.0,
        abs=1e-9,
    )

    # Le point d'intersection doit être situé dans le champ.
    assert (
        -FIELD_WIDTH / 2.0
        <= result.intersection_point[0]
        <= FIELD_WIDTH / 2.0
    )

    assert (
        0.0
        <= result.intersection_point[2]
        <= FIELD_DEPTH
    )


def test_intersection_behind_origin_is_non_visible():
    """
    La droite supportant l'aiguille coupe le plan, mais
    l'intersection se trouve derrière l'origine du segment.

    Le paramètre d'intersection est donc négatif.
    L'intersection n'appartient pas à la partie insérée.
    """
    origin = np.array([
        0.0,
        20.0,
        20.0,
    ])

    # L'aiguille part vers les yS positifs.
    # Le plan yS = 0 se trouve derrière elle.
    direction = np.array([
        0.0,
        1.0,
        0.2,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=40.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        enforce_probe_clearance=False,
    )

    assert (
        result.visibility
        is NeedleVisibility.NON_VISIBLE
    )

    assert result.origin_signed_distance > 0.0
    assert result.tip_signed_distance > 0.0

    assert result.intersection_point is None
    assert result.intersection_distance is None


def test_intersection_beyond_tip_is_non_visible():
    """
    La direction de l'aiguille pointe vers le plan, mais
    la longueur insérée est insuffisante pour l'atteindre.

    L'intersection de la droite existe, mais elle est située
    après la pointe du segment.
    """
    origin = np.array([
        0.0,
        20.0,
        20.0,
    ])

    direction = np.array([
        0.0,
        -1.0,
        0.0,
    ])

    # L'aiguille devrait avancer de 20 mm pour atteindre le
    # plan, mais seulement 10 mm sont insérés.
    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=10.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        enforce_probe_clearance=False,
    )

    assert (
        result.visibility
        is NeedleVisibility.NON_VISIBLE
    )

    assert result.origin_signed_distance == pytest.approx(
        20.0
    )

    assert result.tip_signed_distance == pytest.approx(
        10.0
    )

    assert result.intersection_point is None
    assert result.intersection_distance is None


def test_intersection_outside_field_is_non_visible():
    """
    L'aiguille traverse bien le plan yS = 0, mais le point
    d'intersection est situé trop loin selon xS.

    Le champ s'étend seulement de -40 mm à +40 mm.
    """
    origin = np.array([
        100.0,
        20.0,
        20.0,
    ])

    direction = np.array([
        0.0,
        -1.0,
        0.0,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=40.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        enforce_probe_clearance=False,
    )

    assert (
        result.visibility
        is NeedleVisibility.NON_VISIBLE
    )

    # L'intersection géométrique existe.
    assert result.intersection_point is not None

    # Mais elle se trouve à xS = 100 mm, donc hors du champ.
    assert result.intersection_point[0] == pytest.approx(
        100.0
    )

    assert abs(result.intersection_point[0]) > (
        FIELD_WIDTH / 2.0
    )

    assert "hors du champ" in result.reason.lower()


def test_entry_point_under_probe_is_non_visible():
    """
    L'aiguille serait géométriquement in-plane, mais son
    point d'entrée est placé sous la sonde.

    La sonde fait 40 mm de large, donc elle occupe
    approximativement l'intervalle xS = [-20, 20].
    """
    origin = np.array([
        0.0,
        0.0,
        0.0,
    ])

    direction = np.array([
        1.0,
        0.0,
        1.0,
    ])

    result = classify_needle(
        origin_probe=origin,
        direction_probe=direction,
        insertion_length=40.0,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        distance_tolerance=DISTANCE_TOLERANCE,
        angle_tolerance_degrees=(
            ANGLE_TOLERANCE_DEGREES
        ),
        probe_width=PROBE_WIDTH,
        probe_safety_margin=2.0,
        enforce_probe_clearance=True,
    )

    assert (
        result.visibility
        is NeedleVisibility.NON_VISIBLE
    )

    assert result.entry_is_clear is False

    assert "encombrement" in result.reason.lower()