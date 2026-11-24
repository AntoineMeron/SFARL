"""
Génère la planche « peau » à imprimer : grille ArUco posée À PLAT sur le fantôme, À CÔTÉ du
point d'entrée (elle ne doit pas le couvrir). Elle reste en place pendant la ponction : le
suivi stéréo en déduit le plan de la peau à chaque image.

    pip install opencv-contrib-python numpy pillow
    python planche_peau.py          ->  6_planche_peau.pdf

Imprimer en TAILLE RÉELLE (100 %), vérifier le trait de 100 mm, MESURER le carré noir d'un
marqueur et reporter la valeur dans SKIN_MARKER_MM (reglages.py). Ids 11 à 19 : distincts
de la sonde (0-10), de la plaque (20-31) et de l'aiguille (32-42).
"""

import cv2
import numpy as np
from PIL import Image

import reglages as R

DPI = 600


def px(mm):
    return int(round(mm * DPI / 25.4))


def main():
    cols, rows = R.SKIN_BOARD
    w_mm = cols * R.SKIN_MARKER_MM + (cols - 1) * R.SKIN_SEP_MM
    h_mm = rows * R.SKIN_MARKER_MM + (rows - 1) * R.SKIN_SEP_MM
    margin = R.SKIN_SEP_MM
    sheet = np.full((px(297), px(210)), 255, np.uint8)
    img = R.skin_board().generateImage((px(w_mm), px(h_mm)), marginSize=0, borderBits=1)
    x0, y0 = px(20), px(35)
    sheet[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    # contour de découpe (marge blanche d'un espacement autour de la grille)
    cv2.rectangle(sheet, (x0 - px(margin), y0 - px(margin)),
                  (x0 + img.shape[1] + px(margin), y0 + img.shape[0] + px(margin)), 160, 3)

    def text(s, x, y, scale=0.9):
        cv2.putText(sheet, s, (px(x), px(y)), cv2.FONT_HERSHEY_SIMPLEX, scale * DPI / 300, 0, 3,
                    cv2.LINE_AA)

    ids = f"{R.SKIN_FIRST_ID}-{R.SKIN_FIRST_ID + cols * rows - 1}"
    text(f"Planche PEAU : ids {ids}, marqueurs {R.SKIN_MARKER_MM:g} mm, espace {R.SKIN_SEP_MM:g} mm", 10, 15)
    text("A coller a plat sur le fantome, A COTE du point d'entree (sans le couvrir).", 10, 22, 0.8)
    yl = 35 + h_mm + 25
    cv2.line(sheet, (px(20), px(yl)), (px(120), px(yl)), 0, 5)
    for x in (20, 120):
        cv2.line(sheet, (px(x), px(yl - 2)), (px(x), px(yl + 2)), 0, 5)
    text("Controle d'echelle : ce trait doit mesurer 100 mm", 20, yl - 4, 0.8)
    Image.fromarray(sheet).convert("1").save("6_planche_peau.pdf", resolution=DPI)
    print(f"-> 6_planche_peau.pdf ({w_mm:g} x {h_mm:g} mm, ids {ids})")


if __name__ == "__main__":
    main()
