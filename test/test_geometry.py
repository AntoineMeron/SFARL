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