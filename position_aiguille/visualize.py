import numpy as np

from src.classifier import classify_needle
from src.visualization import visualize_classification


FIELD_WIDTH = 80.0
FIELD_DEPTH = 60.0
PROBE_WIDTH = 40.0


def select_simulation_case() -> str:
    """
    Demande à l'utilisateur quel cas afficher.
    """
    print()
    print("Choisir une situation à visualiser :")
    print("1 - Aiguille IN_PLANE")
    print("2 - Aiguille OUT_OF_PLANE")
    print("3 - Aiguille parallèle mais décalée")
    print("4 - Point d'entrée sous la sonde")
    print()

    return input("Choix : ").strip()


def create_case(choice: str):
    """
    Crée et classifie le cas sélectionné.
    """
    common_parameters = {
        "field_width": FIELD_WIDTH,
        "field_depth": FIELD_DEPTH,
        "distance_tolerance": 3.0,
        "angle_tolerance_degrees": 5.0,
        "probe_width": PROBE_WIDTH,
        "probe_safety_margin": 2.0,
    }

    if choice == "1":
        return classify_needle(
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
            **common_parameters,
        )

    if choice == "2":
        return classify_needle(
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
            enforce_probe_clearance=False,
            **common_parameters,
        )

    if choice == "3":
        return classify_needle(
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
            **common_parameters,
        )

    if choice == "4":
        return classify_needle(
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
            **common_parameters,
        )

    raise ValueError(
        "Choix invalide. Utiliser 1, 2, 3 ou 4."
    )


def main():
    choice = select_simulation_case()

    try:
        result = create_case(choice)

    except ValueError as error:
        print(error)
        return

    print()
    print("Classification :", result.visibility.value)
    print("Raison :", result.reason)
    print(
        "Angle hors-plan :",
        f"{result.out_of_plane_angle_degrees:.2f} degrés",
    )

    visualize_classification(
        result=result,
        field_width=FIELD_WIDTH,
        field_depth=FIELD_DEPTH,
        probe_width=PROBE_WIDTH,
    )


if __name__ == "__main__":
    main()