import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.classifier import (
    ClassificationResult,
    NeedleVisibility,
)


COLORS = {
    NeedleVisibility.IN_PLANE: "green",
    NeedleVisibility.OUT_OF_PLANE: "orange",
    NeedleVisibility.NON_VISIBLE: "red",
}


def set_axes_equal(ax) -> None:
    """
    Impose la même étendue sur les axes x, y et z et un rapport
    d'aspect 1:1:1.

    Matplotlib n'utilise pas automatiquement la même échelle sur
    les trois axes d'un graphique 3D. Sans cette fonction, les
    angles et les distances semblent déformés.

    Le sens de chaque axe est conservé : un axe inversé (limites
    décroissantes) le reste.
    """
    axes = (
        (ax.get_xlim3d, ax.set_xlim3d),
        (ax.get_ylim3d, ax.set_ylim3d),
        (ax.get_zlim3d, ax.set_zlim3d),
    )

    limits = [getter() for getter, _ in axes]

    plot_radius = 0.5 * max(
        abs(upper - lower) for lower, upper in limits
    )

    for (lower, upper), (_, setter) in zip(limits, axes):
        middle = 0.5 * (lower + upper)
        is_inverted = lower > upper

        if is_inverted:
            setter(middle + plot_radius, middle - plot_radius)
        else:
            setter(middle - plot_radius, middle + plot_radius)

    # Sans cela, la boîte 3D est déformée (4:4:3 par défaut).
    ax.set_box_aspect((1.0, 1.0, 1.0))


def draw_coordinate_system(
    ax,
    axis_length: float = 20.0,
) -> None:
    """
    Affiche le repère local de la sonde.

    xS : rouge
    yS : vert
    zS : bleu
    """
    origin = np.zeros(3)

    ax.quiver(
        *origin,
        axis_length,
        0.0,
        0.0,
        color="red",
        linewidth=2.0,
        arrow_length_ratio=0.15,
    )

    ax.quiver(
        *origin,
        0.0,
        axis_length,
        0.0,
        color="green",
        linewidth=2.0,
        arrow_length_ratio=0.15,
    )

    ax.quiver(
        *origin,
        0.0,
        0.0,
        axis_length,
        color="blue",
        linewidth=2.0,
        arrow_length_ratio=0.15,
    )

    ax.text(
        axis_length,
        0.0,
        0.0,
        "xS",
        color="red",
        fontsize=10,
        fontweight="bold",
    )

    ax.text(
        0.0,
        axis_length,
        0.0,
        "yS",
        color="green",
        fontsize=10,
        fontweight="bold",
    )

    ax.text(
        0.0,
        0.0,
        axis_length,
        "zS",
        color="blue",
        fontsize=10,
        fontweight="bold",
    )


def draw_phantom_surface(
    ax,
    surface_width: float,
    surface_length: float,
) -> None:
    """
    Dessine la surface du fantôme dans le plan zS = 0.
    """
    half_width = surface_width / 2.0
    half_length = surface_length / 2.0

    vertices = [
        [
            (-half_width, -half_length, 0.0),
            (half_width, -half_length, 0.0),
            (half_width, half_length, 0.0),
            (-half_width, half_length, 0.0),
        ]
    ]

    surface = Poly3DCollection(
        vertices,
        facecolor="lightgray",
        edgecolor="gray",
        alpha=0.25,
    )

    ax.add_collection3d(surface)


def draw_probe(
    ax,
    probe_width: float,
    probe_length: float,
    probe_height: float = 8.0,
) -> None:
    """
    Dessine une représentation simplifiée de la sonde.

    La sonde est centrée sur l'origine.

    - largeur selon xS ;
    - longueur selon yS ;
    - hauteur au-dessus de la surface selon zS négatif.

    Le fantôme utilise zS positif vers la profondeur.
    La sonde est donc dessinée entre zS = -probe_height
    et zS = 0.
    """
    half_width = probe_width / 2.0
    half_length = probe_length / 2.0

    x_min = -half_width
    x_max = half_width

    y_min = -half_length
    y_max = half_length

    z_min = -probe_height
    z_max = 0.0

    vertices = np.array([
        [x_min, y_min, z_min],
        [x_max, y_min, z_min],
        [x_max, y_max, z_min],
        [x_min, y_max, z_min],
        [x_min, y_min, z_max],
        [x_max, y_min, z_max],
        [x_max, y_max, z_max],
        [x_min, y_max, z_max],
    ])

    faces = [
        [vertices[0], vertices[1], vertices[2], vertices[3]],
        [vertices[4], vertices[5], vertices[6], vertices[7]],
        [vertices[0], vertices[1], vertices[5], vertices[4]],
        [vertices[1], vertices[2], vertices[6], vertices[5]],
        [vertices[2], vertices[3], vertices[7], vertices[6]],
        [vertices[3], vertices[0], vertices[4], vertices[7]],
    ]

    probe = Poly3DCollection(
        faces,
        facecolor="royalblue",
        edgecolor="navy",
        alpha=0.65,
    )

    ax.add_collection3d(probe)


def draw_ultrasound_field(
    ax,
    field_width: float,
    field_depth: float,
    field_thickness: float = 2.0,
) -> None:
    """
    Dessine le champ échographique.

    Le plan central est yS = 0.

    Le paramètre field_thickness représente une petite
    épaisseur autour du plan afin de le rendre visible.
    """
    half_width = field_width / 2.0
    half_thickness = field_thickness / 2.0

    vertices = [
        [
            (-half_width, -half_thickness, 0.0),
            (half_width, -half_thickness, 0.0),
            (half_width, -half_thickness, field_depth),
            (-half_width, -half_thickness, field_depth),
        ],
        [
            (-half_width, half_thickness, 0.0),
            (half_width, half_thickness, 0.0),
            (half_width, half_thickness, field_depth),
            (-half_width, half_thickness, field_depth),
        ],
    ]

    field = Poly3DCollection(
        vertices,
        facecolor="cyan",
        edgecolor="deepskyblue",
        alpha=0.15,
    )

    ax.add_collection3d(field)

    # Contour du plan central yS = 0.
    x_values = [
        -half_width,
        half_width,
        half_width,
        -half_width,
        -half_width,
    ]

    y_values = [0.0] * 5

    z_values = [
        0.0,
        0.0,
        field_depth,
        field_depth,
        0.0,
    ]

    ax.plot(
        x_values,
        y_values,
        z_values,
        color="deepskyblue",
        linewidth=1.5,
        linestyle="--",
        label="Champ échographique",
    )


def draw_needle(
    ax,
    result: ClassificationResult,
) -> None:
    """
    Dessine l'aiguille à partir du résultat de classification.
    """
    color = COLORS[result.visibility]

    origin = result.origin
    tip = result.tip

    start = (
        result.inserted_start
        if result.inserted_start is not None
        else origin
    )

    # Partie réellement insérée : de l'entrée cutanée à la pointe.
    ax.plot(
        [start[0], tip[0]],
        [start[1], tip[1]],
        [start[2], tip[2]],
        color=color,
        linewidth=4.0,
        label=f"Aiguille insérée : {result.visibility.value}",
    )

    # Partie située entre l'origine suivie et l'entrée cutanée
    # (moyeu, marqueur) : hors du fantôme, non comptée dans la
    # longueur insérée.
    if np.linalg.norm(start - origin) > 1e-6:
        ax.plot(
            [origin[0], start[0]],
            [origin[1], start[1]],
            [origin[2], start[2]],
            color="gray",
            linewidth=2.0,
            linestyle="--",
            label="Axe hors insertion",
        )

    # Origine du segment suivi.
    ax.scatter(
        origin[0],
        origin[1],
        origin[2],
        color="black",
        s=40,
        marker="o",
        label="Origine du segment",
    )

    # Point d'entrée sur la peau (zS = 0), s'il diffère de l'origine.
    if (
        result.entry_point is not None
        and np.linalg.norm(result.entry_point - origin) > 1e-6
    ):
        entry = result.entry_point

        ax.scatter(
            entry[0],
            entry[1],
            entry[2],
            color="white",
            edgecolor="black",
            s=70,
            marker="s",
            label="Entrée sur la peau",
        )

    # Pointe de l'aiguille.
    ax.scatter(
        tip[0],
        tip[1],
        tip[2],
        color=color,
        edgecolor="black",
        s=90,
        marker="^",
        label="Pointe",
    )

    if result.intersection_point is not None:
        intersection = result.intersection_point

        ax.scatter(
            intersection[0],
            intersection[1],
            intersection[2],
            color="gold",
            edgecolor="black",
            s=110,
            marker="X",
            label="Intersection avec le plan",
        )

    elif (
        result.visibility == NeedleVisibility.OUT_OF_PLANE
        and result.field_contact_point is not None
    ):
        contact = result.field_contact_point

        ax.scatter(
            contact[0],
            contact[1],
            contact[2],
            color="gold",
            edgecolor="black",
            s=110,
            marker="D",
            label="Entrée dans la tranche observée",
        )


def draw_projection_on_plane(
    ax,
    result: ClassificationResult,
) -> None:
    """
    Dessine la projection orthogonale de l'aiguille
    sur le plan yS = 0.

    Cette projection aide à comprendre la composante
    hors-plan de l'aiguille.
    """
    projected_origin = result.origin.copy()
    projected_tip = result.tip.copy()

    projected_origin[1] = 0.0
    projected_tip[1] = 0.0

    ax.plot(
        [projected_origin[0], projected_tip[0]],
        [0.0, 0.0],
        [projected_origin[2], projected_tip[2]],
        color="gray",
        linewidth=2.0,
        linestyle=":",
        label="Projection sur le plan",
    )

    # Relier les extrémités réelles à leurs projections.
    ax.plot(
        [result.origin[0], projected_origin[0]],
        [result.origin[1], projected_origin[1]],
        [result.origin[2], projected_origin[2]],
        color="gray",
        linewidth=1.0,
        linestyle=":",
    )

    ax.plot(
        [result.tip[0], projected_tip[0]],
        [result.tip[1], projected_tip[1]],
        [result.tip[2], projected_tip[2]],
        color="gray",
        linewidth=1.0,
        linestyle=":",
    )


def add_information_box(
    ax,
    result: ClassificationResult,
) -> None:
    """
    Ajoute les principales informations mathématiques
    dans la figure.
    """
    information = (
        f"Classe : {result.visibility.value}\n"
        f"Angle hors-plan : "
        f"{result.out_of_plane_angle_degrees:.2f}°\n"
        f"Distance entrée : "
        f"{(result.inserted_start_signed_distance if result.inserted_start_signed_distance is not None else result.origin_signed_distance):.2f} mm\n"
        f"Distance pointe : "
        f"{result.tip_signed_distance:.2f} mm\n"
        f"Tolérance : ±{result.distance_tolerance:g} mm\n"
        f"Entrée libre : {result.entry_is_clear}"
    )

    ax.text2D(
        0.02,
        0.98,
        information,
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": COLORS[result.visibility],
            "alpha": 0.9,
        },
    )


def visualize_classification(
    result: ClassificationResult,
    field_width: float | None = None,
    field_depth: float | None = None,
    probe_width: float | None = None,
    probe_length: float | None = None,
    phantom_width: float = 130.0,
    phantom_length: float = 100.0,
    show_projection: bool = True,
    show_coordinates: bool = True,
    show: bool = True,
    save_path: str | None = None,
) -> None:
    """
    Affiche une scène 3D complète.

    Les dimensions du champ et de la sonde sont lues dans le
    résultat de classification, ce qui garantit que la figure
    montre exactement le modèle utilisé pour classer. Les
    paramètres field_width, field_depth, probe_width et
    probe_length ne servent qu'à les remplacer.

    La figure respecte le repère physique (xS, yS, zS) :
    l'axe zS est orienté vers le bas (profondeur) et l'axe yS
    est inversé en même temps, afin que la vue reste une
    rotation du repère direct et non une image en miroir.

    Parameters
    ----------
    result:
        Résultat retourné par classify_needle.

    phantom_width, phantom_length:
        Dimensions affichées de la surface du fantôme.

    show_projection:
        Affiche la projection de l'aiguille dans le plan.

    show_coordinates:
        Affiche les axes xS, yS et zS.

    show:
        Appelle plt.show().

    save_path:
        Si renseigné, enregistre la figure dans ce fichier.
    """
    if field_width is None:
        field_width = result.field_width

    if field_depth is None:
        field_depth = result.field_depth

    if probe_width is None:
        probe_width = result.probe_width

    if probe_length is None:
        probe_length = result.probe_length

    if probe_length is None:
        probe_length = 20.0

    if field_width is None or field_depth is None:
        raise ValueError(
            "field_width et field_depth sont nécessaires."
        )

    if probe_width is None:
        probe_width = 40.0

    figure = plt.figure(
        figsize=(11, 8)
    )

    ax = figure.add_subplot(
        111,
        projection="3d",
    )

    draw_phantom_surface(
        ax=ax,
        surface_width=phantom_width,
        surface_length=phantom_length,
    )

    draw_probe(
        ax=ax,
        probe_width=probe_width,
        probe_length=probe_length,
    )

    # L'épaisseur dessinée est celle de la zone observée par le
    # classifieur : deux fois la tolérance de distance.
    draw_ultrasound_field(
        ax=ax,
        field_width=field_width,
        field_depth=field_depth,
        field_thickness=2.0 * result.distance_tolerance,
    )

    draw_needle(
        ax=ax,
        result=result,
    )

    if show_projection:
        draw_projection_on_plane(
            ax=ax,
            result=result,
        )

    if show_coordinates:
        draw_coordinate_system(
            ax=ax,
            axis_length=15.0,
        )

    add_information_box(
        ax=ax,
        result=result,
    )

    ax.set_title(
        "Simulation aiguille - plan échographique\n"
        f"{result.visibility.value}",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("xS - horizontal (mm)")
    ax.set_ylabel("yS - hors-plan (mm)")
    ax.set_zlabel("zS - profondeur (mm)")

    margin = 15.0

    ax.set_xlim(
        -phantom_width / 2.0,
        phantom_width / 2.0,
    )

    y_values = [
        result.origin[1],
        result.tip[1],
        (
            result.inserted_start[1]
            if result.inserted_start is not None
            else result.origin[1]
        ),
        -probe_length / 2.0,
        probe_length / 2.0,
    ]

    y_min = min(y_values) - margin
    y_max = max(y_values) + margin

    # yS et zS sont inversés ensemble (rotation de 180 degrés
    # autour de xS) : zS vers le bas, sans image en miroir.
    ax.set_ylim(y_max, y_min)

    z_values = [
        result.origin[2],
        result.tip[2],
        field_depth,
    ]

    ax.set_zlim(
        max(z_values) + margin,
        min(-15.0, min(z_values) - margin),
    )

    set_axes_equal(ax)

    # Angle initial de la caméra virtuelle.
    ax.view_init(
        elev=24,
        azim=-58,
    )

    # Suppression des doublons dans la légende.
    handles, labels = ax.get_legend_handles_labels()

    unique_labels = {}

    for handle, label in zip(handles, labels):
        if label not in unique_labels:
            unique_labels[label] = handle

    ax.legend(
        unique_labels.values(),
        unique_labels.keys(),
        loc="upper right",
        fontsize=8,
    )

    ax.grid(True)

    plt.tight_layout()

    if save_path is not None:
        figure.savefig(save_path, dpi=130)

    if show:
        plt.show()