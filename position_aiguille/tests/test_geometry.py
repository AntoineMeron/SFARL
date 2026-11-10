import numpy as np
import pytest

from src.geometry import (
    PROBE_PLANE_NORMAL,
    distance_to_plane,
    needle_tip,
    normalize,
    point_on_needle,
    signed_distance_to_plane,
)


def test_normalize_vector():
    vector = np.array([0.0, 3.0, 4.0])

    result = normalize(vector)

    expected = np.array([0.0, 0.6, 0.8])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-9,
    )

    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_normalize_zero_vector_raises_error():
    vector = np.array([0.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        normalize(vector)


def test_point_exactly_in_probe_plane():
    plane_origin = np.array([0.0, 0.0, 0.0])

    point = np.array([
        20.0,
        0.0,
        40.0,
    ])

    distance = distance_to_plane(
        point=point,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert distance == pytest.approx(0.0)


def test_point_five_millimeters_from_plane():
    plane_origin = np.array([0.0, 0.0, 0.0])

    point = np.array([
        20.0,
        5.0,
        40.0,
    ])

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

def test_needle_tip_in_plane_at_45_degrees():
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

    insertion_length = 40.0

    tip = needle_tip(
        origin=origin,
        direction=direction,
        insertion_length=insertion_length,
    )

    expected_tip = np.array([
        -30.0 + 40.0 / np.sqrt(2.0),
        0.0,
        40.0 / np.sqrt(2.0),
    ])

    np.testing.assert_allclose(
        tip,
        expected_tip,
        atol=1e-9,
    )
def test_distance_between_origin_and_tip_equals_insertion_length():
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

    insertion_length = 40.0

    tip = needle_tip(
        origin=origin,
        direction=direction,
        insertion_length=insertion_length,
    )

    measured_length = np.linalg.norm(
        tip - origin
    )

    assert measured_length == pytest.approx(
        insertion_length
    )

@pytest.mark.parametrize(
    "distance",
    [
        0.0,
        10.0,
        20.0,
        30.0,
        40.0,
    ],
)
def test_all_sampled_points_of_in_plane_needle_are_in_plane(
    distance,
):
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

    point = point_on_needle(
        origin=origin,
        direction=direction,
        distance=distance,
    )

    plane_origin = np.array([
        0.0,
        0.0,
        0.0,
    ])

    point_distance = distance_to_plane(
        point=point,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert point_distance == pytest.approx(0.0)

def test_negative_insertion_length_raises_error():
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

    with pytest.raises(ValueError):
        needle_tip(
            origin=origin,
            direction=direction,
            insertion_length=-10.0,
        )

def test_needle_with_y_component_leaves_probe_plane():
    origin = np.array([
        -30.0,
        0.0,
        0.0,
    ])

    direction = np.array([
        1.0,
        0.2,
        1.0,
    ])

    tip = needle_tip(
        origin=origin,
        direction=direction,
        insertion_length=40.0,
    )

    plane_origin = np.array([
        0.0,
        0.0,
        0.0,
    ])

    origin_distance = distance_to_plane(
        point=origin,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    tip_distance = distance_to_plane(
        point=tip,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    assert origin_distance == pytest.approx(0.0)
    assert tip_distance > 0.0
