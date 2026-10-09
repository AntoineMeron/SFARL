from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.geometry import (
    PROBE_PLANE_NORMAL,
    angle_with_plane,
    as_vector_3d,
    entry_point_is_clear_of_probe,
    needle_tip,
    normalize,
    point_is_in_ultrasound_field,
    segment_intersects_field_xz,
    segment_plane_intersection,
    signed_distance_to_plane,
)


class NeedleVisibility(Enum):
    """
    Classes possibles pour la visibilité de l'aiguille.
    """

    IN_PLANE = "IN_PLANE"
    OUT_OF_PLANE = "OUT_OF_PLANE"
    NON_VISIBLE = "NON_VISIBLE"


@dataclass
class ClassificationResult:
    """
    Résultat détaillé de la classification.
    """

    visibility: NeedleVisibility

    origin: np.ndarray
    tip: np.ndarray
    direction: np.ndarray

    origin_signed_distance: float
    tip_signed_distance: float

    out_of_plane_angle_degrees: float

    intersection_point: np.ndarray | None
    intersection_distance: float | None

    entry_is_clear: bool
    segment_intersects_field: bool

    reason: str


def classify_needle(
    origin_probe: np.ndarray,
    direction_probe: np.ndarray,
    insertion_length: float,
    field_width: float,
    field_depth: float,
    distance_tolerance: float = 3.0,
    angle_tolerance_degrees: float = 5.0,
    probe_width: float = 40.0,
    probe_safety_margin: float = 2.0,
    surface_tolerance: float = 1.0,
    enforce_probe_clearance: bool = True,
) -> ClassificationResult:
    """
    Classifie une aiguille exprimée dans le repère de la sonde.

    Le repère utilisé est :

        xS : axe horizontal dans l'image ;
        yS : axe hors du plan ;
        zS : profondeur.

    Le plan échographique est :

        yS = 0

    Classification
    --------------
    IN_PLANE :
        - origine et pointe dans la bande de tolérance ;
        - angle hors-plan inférieur à la tolérance ;
        - segment intersectant le champ xS-zS.

    OUT_OF_PLANE :
        - segment coupant le plan yS = 0 ;
        - intersection située dans le champ échographique ;
        - aiguille non classée IN_PLANE.

    NON_VISIBLE :
        - aucun des critères précédents n'est satisfait.

    Parameters
    ----------
    origin_probe:
        Origine du segment inséré, dans le repère sonde.

    direction_probe:
        Direction de l'aiguille, dans le repère sonde.

    insertion_length:
        Longueur insérée.

    field_width:
        Largeur du champ échographique.

    field_depth:
        Profondeur maximale du champ.

    distance_tolerance:
        Distance maximale admise au plan.

    angle_tolerance_degrees:
        Angle hors-plan maximal pour IN_PLANE.

    probe_width:
        Largeur physique de la sonde.

    probe_safety_margin:
        Marge entre la sonde et le point d'entrée.

    surface_tolerance:
        Tolérance sur la position de la surface zS = 0.

    enforce_probe_clearance:
        Si True, un point d'entrée sous la sonde entraîne
        une classification NON_VISIBLE.
    """
    if insertion_length < 0:
        raise ValueError(
            "La longueur insérée ne peut pas être négative."
        )

    if distance_tolerance < 0:
        raise ValueError(
            "La tolérance de distance ne peut pas être négative."
        )

    if not 0.0 <= angle_tolerance_degrees <= 90.0:
        raise ValueError(
            "La tolérance angulaire doit être comprise "
            "entre 0 et 90 degrés."
        )

    origin = as_vector_3d(
        origin_probe,
        "origin_probe",
    )

    direction = normalize(
        as_vector_3d(
            direction_probe,
            "direction_probe",
        )
    )

    tip = needle_tip(
        origin=origin,
        direction=direction,
        insertion_length=insertion_length,
    )

    plane_origin = np.zeros(3)

    origin_signed_distance = signed_distance_to_plane(
        point=origin,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    tip_signed_distance = signed_distance_to_plane(
        point=tip,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    out_of_plane_angle_degrees = angle_with_plane(
        direction=direction,
        plane_normal=PROBE_PLANE_NORMAL,
        degrees=True,
    )

    entry_is_clear = entry_point_is_clear_of_probe(
        entry_point_probe=origin,
        probe_width=probe_width,
        safety_margin=probe_safety_margin,
        surface_tolerance=surface_tolerance,
    )

    segment_intersects_field = (
        segment_intersects_field_xz(
            segment_start=origin,
            segment_end=tip,
            field_width=field_width,
            field_depth=field_depth,
        )
    )

    origin_is_close_to_plane = (
        abs(origin_signed_distance)
        <= distance_tolerance
    )

    tip_is_close_to_plane = (
        abs(tip_signed_distance)
        <= distance_tolerance
    )

    angle_is_in_plane = (
        out_of_plane_angle_degrees
        <= angle_tolerance_degrees
    )

    clearance_is_valid = (
        entry_is_clear
        or not enforce_probe_clearance
    )

    # Premier cas : aiguille IN_PLANE.
    if (
        origin_is_close_to_plane
        and tip_is_close_to_plane
        and angle_is_in_plane
        and segment_intersects_field
        and clearance_is_valid
    ):
        return ClassificationResult(
            visibility=NeedleVisibility.IN_PLANE,
            origin=origin,
            tip=tip,
            direction=direction,
            origin_signed_distance=origin_signed_distance,
            tip_signed_distance=tip_signed_distance,
            out_of_plane_angle_degrees=(
                out_of_plane_angle_degrees
            ),
            intersection_point=None,
            intersection_distance=None,
            entry_is_clear=entry_is_clear,
            segment_intersects_field=(
                segment_intersects_field
            ),
            reason=(
                "L'aiguille est proche du plan sur toute sa "
                "longueur, son angle hors-plan est faible et "
                "sa projection traverse le champ échographique."
            ),
        )

    # Deuxième cas : recherche d'une intersection OUT_OF_PLANE.
    (
        has_intersection,
        intersection_point,
        intersection_distance,
    ) = segment_plane_intersection(
        segment_origin=origin,
        segment_direction=direction,
        segment_length=insertion_length,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    intersection_is_in_field = False

    if has_intersection and intersection_point is not None:
        intersection_is_in_field = (
            point_is_in_ultrasound_field(
                point_probe=intersection_point,
                field_width=field_width,
                field_depth=field_depth,
                plane_tolerance=distance_tolerance,
            )
        )

    if (
        has_intersection
        and intersection_is_in_field
        and clearance_is_valid
    ):
        return ClassificationResult(
            visibility=NeedleVisibility.OUT_OF_PLANE,
            origin=origin,
            tip=tip,
            direction=direction,
            origin_signed_distance=origin_signed_distance,
            tip_signed_distance=tip_signed_distance,
            out_of_plane_angle_degrees=(
                out_of_plane_angle_degrees
            ),
            intersection_point=intersection_point,
            intersection_distance=intersection_distance,
            entry_is_clear=entry_is_clear,
            segment_intersects_field=True,
            reason=(
                "L'aiguille coupe le plan échographique en un "
                "point situé dans les limites du champ."
            ),
        )

    # Dernier cas : aiguille non visible.
    if enforce_probe_clearance and not entry_is_clear:
        reason = (
            "Le point d'entrée est incompatible avec "
            "l'encombrement physique de la sonde."
        )

    elif not segment_intersects_field and not has_intersection:
        reason = (
            "Le segment ne traverse ni le plan ni les limites "
            "du champ échographique."
        )

    elif has_intersection and not intersection_is_in_field:
        reason = (
            "Le segment coupe le plan, mais le point "
            "d'intersection est hors du champ échographique."
        )

    elif (
        angle_is_in_plane
        and not origin_is_close_to_plane
        and not tip_is_close_to_plane
    ):
        reason = (
            "L'aiguille est presque parallèle au plan, "
            "mais elle est décalée hors de celui-ci."
        )

    else:
        reason = (
            "L'aiguille ne satisfait pas les conditions "
            "de visibilité dans le champ échographique."
        )

    return ClassificationResult(
        visibility=NeedleVisibility.NON_VISIBLE,
        origin=origin,
        tip=tip,
        direction=direction,
        origin_signed_distance=origin_signed_distance,
        tip_signed_distance=tip_signed_distance,
        out_of_plane_angle_degrees=(
            out_of_plane_angle_degrees
        ),
        intersection_point=intersection_point,
        intersection_distance=intersection_distance,
        entry_is_clear=entry_is_clear,
        segment_intersects_field=(
            segment_intersects_field
        ),
        reason=reason,
    )