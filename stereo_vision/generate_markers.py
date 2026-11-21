"""
Génère des marqueurs ArUco imprimables à la bonne taille (300 DPI).

    python generate_markers.py --ids 0 --size 40          # référence fantôme
    python generate_markers.py --ids 1 2 3 4 5 --size 30  # faces du cube

IMPORTANT : imprimer à 100 % (« taille réelle », pas « ajuster à la page »)
puis MESURER au pied à coulisse le côté du carré noir et reporter la valeur
mesurée dans cube_height.py. Chaque marqueur a une marge blanche d'un
module autour du carré noir (nécessaire à la détection).
"""

import argparse
import os

import cv2
import numpy as np

DPI = 300


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--size", type=float, required=True, help="côté du carré noir en mm")
    p.add_argument("--dict", default="DICT_4X4_50")
    p.add_argument("--out", default="markers")
    a = p.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    px = int(round(a.size / 25.4 * DPI))
    os.makedirs(a.out, exist_ok=True)

    for marker_id in a.ids:
        if hasattr(cv2.aruco, "generateImageMarker"):
            img = cv2.aruco.generateImageMarker(dictionary, marker_id, px)
        else:
            img = cv2.aruco.drawMarker(dictionary, marker_id, px)
        margin = px // 6
        img = cv2.copyMakeBorder(img, margin, margin, margin, margin,
                                 cv2.BORDER_CONSTANT, value=255)
        # fin cadre gris de découpe
        img = cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=180)
        name = os.path.join(a.out, f"{a.dict}_id{marker_id}_{a.size:g}mm.png")
        # écrit la résolution dans le PNG pour une impression à l'échelle
        ok, buf = cv2.imencode(".png", img)
        cv2.imwrite(name, img)
        try:
            from PIL import Image
            Image.open(name).save(name, dpi=(DPI, DPI))
        except ImportError:
            pass
        print("écrit :", name, f"({px} px = {a.size} mm à {DPI} DPI)")


if __name__ == "__main__":
    main()
