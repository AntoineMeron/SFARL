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
    segment_intersects_field_volume,
    segment_plane_intersection,
    signed_distance_to_plane,
    skin_entry_point,
)


# Composante minimale de la direction selon zS pour considérer que
# l'aiguille s'enfonce dans le fantôme.
DEPTH_DIRECTION_TOLERANCE = 1e-9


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

    # Croisement du segment inséré avec le plan central yS = 0
    # (distance mesurée depuis inserted_start).
    intersection_point: np.ndarray | None
    intersection_distance: float | None

    entry_is_clear: bool

    # True si le segment touche le volume observé
    # (tranche |yS| <= tolérance, dans les limites du champ).
    segment_intersects_field: bool

    reason: str

    # Point où l'axe de l'aiguille traverse la surface zS = 0.
    entry_point: np.ndarray | None = None
    entry_distance: float | None = None

    # Premier contact du segment inséré avec le volume observé
    # (distance mesurée depuis inserted_start).
    field_contact_point: np.ndarray | None = None
    field_contact_distance: float | None = None

    goes_into_phantom: bool = True

    # Début du segment réellement inséré (= entrée cutanée) et sa
    # distance signée au plan. Le segment inséré va de ce point à tip.
    inserted_start: np.ndarray | None = None
    inserted_start_signed_distance: float | None = None

    # Paramètres du modèle, conservés pour la visualisation.
    distance_tolerance: float = 3.0
    field_width: float | None = None
    field_depth: float | None = None
    probe_width: float | None = None
    probe_length: float | None = None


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
    probe_length: float | None = 20.0,
) -> ClassificationResult:
    """
    Classifie une aiguille exprimée dans le repère de la sonde.

    Le repère utilisé est :

        xS : axe horizontal dans l'image ;
        yS : axe hors du plan ;
        zS : profondeur (zS = 0 : surface du fantôme).

    Le plan échographique est yS = 0. La zone observée est une
    tranche d'épaisseur 2 * distance_tolerance autour de ce plan,
    limitée à |xS| <= field_width / 2 et 0 <= zS <= field_depth.

    Segment inséré
    --------------
    origin_probe est un point de référence quelconque de l'axe de
    l'aiguille (marqueur, moyeu, point déjà enfoncé…). Le segment
    réellement inséré commence au point d'entrée sur la peau E,
    intersection de l'axe avec zS = 0, et se termine à la pointe :

        pointe = E + insertion_length * direction

    insertion_length est donc la longueur insérée mesurée depuis la
    peau, et non la distance entre origin_probe et la pointe. Si
    origin_probe est à moins de surface_tolerance de la surface, E
    est confondu avec origin_probe.

    Si l'axe est parallèle à la surface et à distance de celle-ci,
    il n'y a pas de point d'entrée : le segment est alors compté
    depuis origin_probe, et l'aiguille est NON_VISIBLE.

    Conditions préalables (sinon NON_VISIBLE)
    -----------------------------------------
    - l'aiguille est dirigée vers la profondeur (uz > 0) ;
    - son point d'entrée sur la peau n'est pas sous l'empreinte rectangulaire
      de la sonde (largeur probe_width selon xS, longueur
      probe_length selon yS, plus la marge de sécurité).
      Cette dernière condition est désactivable avec
      enforce_probe_clearance=False.

    Classification
    --------------
    IN_PLANE :
        - origine et pointe dans la bande de tolérance ;
        - angle hors-plan inférieur à la tolérance ;
        - segment touchant la zone observée.

    OUT_OF_PLANE :
        - segment touchant la zone observée sans être IN_PLANE.
          Le segment peut traverser le plan central ou s'arrêter
          dans la tranche : dans les deux cas il apparaît dans
          l'image, au moins comme un point.

    NON_VISIBLE :
        - aucun des critères précédents n'est satisfait.

    Parameters
    ----------
    origin_probe:
        Point de référence de l'axe de l'aiguille, dans le repère
        sonde. Ce n'est pas obligatoirement un point de la surface :
        le point d'entrée sur la peau est calculé à partir de l'axe.

    direction_probe:
        Direction de l'aiguille (de l'origine vers la pointe).

    insertion_length:
        Longueur insérée, mesurée le long de l'axe depuis le point
        d'entrée sur la peau jusqu'à la pointe.

    field_width:
        Largeur du champ échographique selon xS.

    field_depth:
        Profondeur maximale du champ.

    distance_tolerance:
        Demi-épaisseur de la zone observée autour du plan.

    angle_tolerance_degrees:
        Angle hors-plan maximal pour IN_PLANE.

    probe_width:
        Largeur physique de la sonde selon xS.

    probe_safety_margin:
        Marge entre la sonde et le point d'entrée.

    surface_tolerance:
        Si abs(zS) de l'origine est inférieur à cette valeur,
        l'origine est considérée comme étant le point d'entrée.
        Sert aussi de tolérance sur zS pour l'empreinte de la sonde.

    enforce_probe_clearance:
        Si True, une entrée sous la sonde donne NON_VISIBLE.

    probe_length:
        Longueur physique de la sonde selon yS. None : sonde
        supposée infinie selon yS.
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

    plane_origin = np.zeros(3)

    origin_signed_distance = signed_distance_to_plane(
        point=origin,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    out_of_plane_angle_degrees = angle_with_plane(
        direction=direction,
        plane_normal=PROBE_PLANE_NORMAL,
        degrees=True,
    )

    # ------------------------------------------------------------
    # Entrée sur la peau et pénétration dans le fantôme
    # ------------------------------------------------------------
    entry = skin_entry_point(
        origin=origin,
        direction=direction,
        surface_tolerance=surface_tolerance,
    )

    if entry is None:
        entry_point = None
        entry_distance = None
        entry_is_clear = False
    else:
        entry_point, entry_distance = entry
        entry_is_clear = entry_point_is_clear_of_probe(
            entry_point_probe=entry_point,
            probe_width=probe_width,
            safety_margin=probe_safety_margin,
            surface_tolerance=surface_tolerance,
            probe_length=probe_length,
        )

    goes_into_phantom = bool(
        direction[2] > DEPTH_DIRECTION_TOLERANCE
    )

    # Le segment inséré commence à la peau et finit à la pointe.
    # Sans point d'entrée (axe parallèle à la surface, à distance),
    # on le compte depuis l'origine.
    inserted_start = (
        entry_point if entry_point is not None else origin
    )

    tip = needle_tip(
        origin=inserted_start,
        direction=direction,
        insertion_length=insertion_length,
    )

    inserted_start_signed_distance = signed_distance_to_plane(
        point=inserted_start,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    tip_signed_distance = signed_distance_to_plane(
        point=tip,
        plane_origin=plane_origin,
        plane_normal=PROBE_PLANE_NORMAL,
    )

    clearance_is_valid = (
        entry_is_clear
        or not enforce_probe_clearance
    )

    # ------------------------------------------------------------
    # Zone observée
    # ------------------------------------------------------------
    (
        segment_intersects_field,
        field_fraction_in,
        _field_fraction_out,
    ) = segment_intersects_field_volume(
        segment_start=inserted_start,
        segment_end=tip,
        field_width=field_width,
        field_depth=field_depth,
        plane_tolerance=distance_tolerance,
    )

    field_contact_point = None
    field_contact_distance = None

    if segment_intersects_field and field_fraction_in is not None:
        field_contact_point = (
            inserted_start
            + field_fraction_in * (tip - inserted_start)
        )
        field_contact_distance = float(
            field_fraction_in * insertion_length
        )

    (
        has_intersection,
        intersection_point,
        intersection_distance,
    ) = segment_plane_intersection(
        segment_origin=inserted_start,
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

    start_is_close_to_plane = (
        abs(inserted_start_signed_distance)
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

    penetrates_phantom = (
        goes_into_phantom and entry is not None
    )

    def build_result(
        visibility: NeedleVisibility,
        reason: str,
        report_plane_intersection: bool = True,
    ) -> ClassificationResult:
        return ClassificationResult(
            visibility=visibility,
            origin=origin,
            tip=tip,
            direction=direction,
            origin_signed_distance=origin_signed_distance,
            tip_signed_distance=tip_signed_distance,
            out_of_plane_angle_degrees=(
                out_of_plane_angle_degrees
            ),
            intersection_point=(
                intersection_point
                if report_plane_intersection
                else None
            ),
            intersection_distance=(
                intersection_distance
                if report_plane_intersection
                else None
            ),
            entry_is_clear=entry_is_clear,
            segment_intersects_field=segment_intersects_field,
            reason=reason,
            entry_point=entry_point,
            entry_distance=entry_distance,
            field_contact_point=field_contact_point,
            field_contact_distance=field_contact_distance,
            goes_into_phantom=goes_into_phantom,
            inserted_start=inserted_start,
            inserted_start_signed_distance=(
                inserted_start_signed_distance
            ),
            distance_tolerance=distance_tolerance,
            field_width=field_width,
            field_depth=field_depth,
            probe_width=probe_width,
            probe_length=probe_length,
        )

    # ------------------------------------------------------------
    # Cas IN_PLANE
    # ------------------------------------------------------------
    if (
        penetrates_phantom
        and clearance_is_valid
        and start_is_close_to_plane
        and tip_is_close_to_plane
        and angle_is_in_plane
        and segment_intersects_field
    ):
        return build_result(
            NeedleVisibility.IN_PLANE,
            reason=(
                "L'aiguille reste dans la bande de "
                f"±{distance_tolerance:g} mm autour du plan sur "
                "toute sa longueur, son angle hors-plan est "
                "faible et elle traverse le champ échographique."
            ),
            report_plane_intersection=False,
        )

    # ------------------------------------------------------------
    # Cas OUT_OF_PLANE
    # ------------------------------------------------------------
    if (
        penetrates_phantom
        and clearance_is_valid
        and segment_intersects_field
    ):
        if has_intersection and intersection_is_in_field:
            reason = (
                "L'aiguille coupe le plan échographique en un "
                "point situé dans les limites du champ."
            )
        else:
            reason = (
                "L'aiguille pénètre dans la zone observée "
                f"(tranche de ±{distance_tolerance:g} mm) sans "
                "traverser le plan central : elle apparaît dans "
                "l'image, au moins comme un point."
            )

        return build_result(
            NeedleVisibility.OUT_OF_PLANE,
            reason=reason,
        )

    # ------------------------------------------------------------
    # Cas NON_VISIBLE : on explique la première cause rencontrée
    # ------------------------------------------------------------
    if not goes_into_phantom:
        reason = (
            "L'aiguille n'est pas dirigée vers la profondeur "
            "du fantôme (composante uz <= 0)."
        )

    elif entry is None:
        reason = (
            "Le point d'entrée sur la peau est indéterminé : "
            "l'aiguille est parallèle à la surface, à distance "
            "de celle-ci."
        )

    elif not clearance_is_valid:
        reason = (
            "Le point d'entrée sur la peau "
            f"(xS = {entry_point[0]:.1f}, "
            f"yS = {entry_point[1]:.1f} mm) est sous l'empreinte "
            "de la sonde."
        )

    elif has_intersection and not intersection_is_in_field:
        reason = (
            "Le segment coupe le plan, mais en dehors des "
            "limites du champ échographique."
        )

    elif (
        angle_is_in_plane
        and not start_is_close_to_plane
        and not tip_is_close_to_plane
    ):
        reason = (
            "L'aiguille est presque parallèle au plan, "
            "mais elle est décalée hors de la zone observée."
        )

    else:
        reason = (
            "Le segment ne traverse pas la zone observée "
            f"(tranche de ±{distance_tolerance:g} mm dans les "
            "limites du champ)."
        )

    return build_result(
        NeedleVisibility.NON_VISIBLE,
        reason=reason,
    )