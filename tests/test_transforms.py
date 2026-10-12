import numpy as np
import pytest

from src.transforms import (
    inverse_transform,
    make_transform,
    relative_transform,
    rotation_matrix_from_euler,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
    transform_direction,
    transform_point,
)


def test_identity_transform_does_not_change_point():
    transform = make_transform()

    point = np.array([
        10.0,
        20.0,
        30.0,
    ])

    result = transform_point(
        transform=transform,
        point=point,
    )

    np.testing.assert_allclose(
        result,
        point,
        atol=1e-9,
    )


def test_translation_is_applied_to_point():
    transform = make_transform(
        translation=np.array([
            10.0,
            -5.0,
            20.0,
        ])
    )

    point = np.array([
        1.0,
        2.0,
        3.0,
    ])

    result = transform_point(
        transform=transform,
        point=point,
    )

    expected = np.array([
        11.0,
        -3.0,
        23.0,
    ])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-9,
    )


def test_translation_does_not_change_direction():
    transform = make_transform(
        translation=np.array([
            100.0,
            200.0,
            300.0,
        ])
    )

    direction = np.array([
        1.0,
        0.0,
        0.0,
    ])

    result = transform_direction(
        transform=transform,
        direction=direction,
    )

    np.testing.assert_allclose(
        result,
        direction,
        atol=1e-9,
    )


def test_rotation_z_of_90_degrees():
    rotation = rotation_matrix_z(
        np.deg2rad(90.0)
    )

    transform = make_transform(
        rotation=rotation,
    )

    point = np.array([
        1.0,
        0.0,
        0.0,
    ])

    result = transform_point(
        transform=transform,
        point=point,
    )

    expected = np.array([
        0.0,
        1.0,
        0.0,
    ])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-9,
    )


def test_rotation_x_of_90_degrees():
    rotation = rotation_matrix_x(
        np.deg2rad(90.0)
    )

    transform = make_transform(
        rotation=rotation,
    )

    direction = np.array([
        0.0,
        1.0,
        0.0,
    ])

    result = transform_direction(
        transform=transform,
        direction=direction,
    )

    expected = np.array([
        0.0,
        0.0,
        1.0,
    ])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-9,
    )


def test_rotation_y_of_90_degrees():
    rotation = rotation_matrix_y(
        np.deg2rad(90.0)
    )

    transform = make_transform(
        rotation=rotation,
    )

    direction = np.array([
        0.0,
        0.0,
        1.0,
    ])

    result = transform_direction(
        transform=transform,
        direction=direction,
    )

    expected = np.array([
        1.0,
        0.0,
        0.0,
    ])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-9,
    )


def test_transform_followed_by_inverse_returns_original_point():
    rotation = rotation_matrix_from_euler(
        angle_x_radians=np.deg2rad(10.0),
        angle_y_radians=np.deg2rad(20.0),
        angle_z_radians=np.deg2rad(30.0),
    )

    transform = make_transform(
        rotation=rotation,
        translation=np.array([
            15.0,
            -8.0,
            42.0,
        ]),
    )

    point = np.array([
        5.0,
        12.0,
        -3.0,
    ])

    transformed = transform_point(
        transform=transform,
        point=point,
    )

    recovered = transform_point(
        transform=inverse_transform(transform),
        point=transformed,
    )

    np.testing.assert_allclose(
        recovered,
        point,
        atol=1e-9,
    )


def test_relative_transform_with_translations():
    """
    La sonde est située à x = 100 mm dans le fantôme.
    L'aiguille est située à x = 70 mm.

    Dans le repère de la sonde, l'aiguille doit donc être
    située à x = -30 mm.
    """
    transform_phantom_from_probe = make_transform(
        translation=np.array([
            100.0,
            0.0,
            0.0,
        ])
    )

    transform_phantom_from_needle = make_transform(
        translation=np.array([
            70.0,
            0.0,
            0.0,
        ])
    )

    transform_probe_from_needle = relative_transform(
        transform_world_from_reference=(
            transform_phantom_from_probe
        ),
        transform_world_from_object=(
            transform_phantom_from_needle
        ),
    )

    needle_origin = transform_probe_from_needle[
        :3,
        3,
    ]

    expected = np.array([
        -30.0,
        0.0,
        0.0,
    ])

    np.testing.assert_allclose(
        needle_origin,
        expected,
        atol=1e-9,
    )


def test_composition_of_transformations():
    transform_a_from_b = make_transform(
        translation=np.array([
            10.0,
            0.0,
            0.0,
        ])
    )

    transform_b_from_c = make_transform(
        translation=np.array([
            0.0,
            20.0,
            0.0,
        ])
    )

    transform_a_from_c = (
        transform_a_from_b
        @ transform_b_from_c
    )

    point_c = np.zeros(3)

    point_a = transform_point(
        transform=transform_a_from_c,
        point=point_c,
    )

    expected = np.array([
        10.0,
        20.0,
        0.0,
    ])

    np.testing.assert_allclose(
        point_a,
        expected,
        atol=1e-9,
    )