"""
Capture des paires d'images de calibration.

Touches : s = sauvegarder la paire (seulement si le damier est vu dans les DEUX images)
          f / g = diminuer / augmenter la mise au point     q = quitter

Mise au point (f / g) : à régler UNE FOIS, AVANT la première photo. Damier au
centre, appuyer sur g ou f jusqu'à ce que « nettete » soit maximale, recopier la
valeur « focus » dans FOCUS (camera_settings.py), relancer. Dès qu'une paire est
enregistrée, f / g sont bloquées : toutes les photos doivent avoir la même mise
au point, sinon calibrate.py les écarte.

À l'écran : cadre VERT = damier vu dans les deux images (on peut appuyer sur s),
ROUGE = pas vu. Les contours gris montrent les positions déjà capturées :
il faut couvrir toute la zone commune aux deux caméras, bords compris.

Conseils : damier rigide et bien plan, IMMOBILE au moment de 's' (le poser ou
le caler), bon éclairage, varier fortement les inclinaisons (±30-45° dans les
deux sens) et les distances autour de la distance de travail.
"""

import os

import cv2
import numpy as np

from camera_settings import (CHECKERBOARD, FOCUS, change_focus, open_pair, read_pair,
                             save_calibration_focus)

os.makedirs("calibration_images/left", exist_ok=True)
os.makedirs("calibration_images/right", exist_ok=True)

caps = open_pair()
index = len(os.listdir("calibration_images/left"))
captured = ([], [])   # contours des damiers déjà capturés (gauche, droite), en pixels pleine résolution


def find_board(frame):
    """Coins du damier (recherche rapide sur l'image réduite) ou None."""
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(small, CHECKERBOARD, flags)
    return corners.reshape(-1, 2) * 2 if ok else None


def outline(corners):
    """Contour extérieur du damier (les 4 coins de la grille)."""
    g = corners.reshape(CHECKERBOARD[1], CHECKERBOARD[0], 2)
    return np.array([g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]], np.float32)


def sharpness(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


while True:
    frame_left, frame_right = read_pair(caps)
    if frame_left is None:
        print("Erreur de lecture camera")
        break

    boards = [find_board(f) for f in (frame_left, frame_right)]
    both = all(b is not None for b in boards)

    preview_height = 450
    previews = []
    for side, (frame, board) in enumerate(zip((frame_left, frame_right), boards)):
        scale = preview_height / frame.shape[0]
        p = cv2.resize(frame, (int(frame.shape[1] * scale), preview_height))
        for poly in captured[side]:
            cv2.polylines(p, [(poly * scale).astype(np.int32)], True, (160, 160, 160), 1)
        if board is not None:
            cv2.polylines(p, [(outline(board) * scale).astype(np.int32)], True,
                          (0, 255, 0) if both else (0, 0, 255), 2)
        cv2.putText(p, f"nettete {sharpness(frame):.0f}   focus {caps[side].get(cv2.CAP_PROP_FOCUS):g}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        previews.append(p)
    if index == 0 and FOCUS is None:
        cv2.putText(previews[1], "1) regler la nettete avec f/g  2) recopier focus dans FOCUS",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    elif index > 0:
        cv2.putText(previews[1], "mise au point VERROUILLEE", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    cv2.putText(previews[0], f"paires : {index}  " + ("damier OK -> s" if both else "damier non vu"),
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if both else (0, 0, 255), 2)
    cv2.imshow("Stereo capture", cv2.hconcat(previews))

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        if both:
            if index == 0:
                save_calibration_focus(caps)       # mise au point utilisée pour la calibration
            cv2.imwrite(f"calibration_images/left/{index:02d}.png", frame_left)
            cv2.imwrite(f"calibration_images/right/{index:02d}.png", frame_right)
            for side in (0, 1):
                captured[side].append(outline(boards[side]))
            print(f"Paire {index} sauvegardee ({frame_left.shape[1]}x{frame_left.shape[0]})")
            index += 1
        else:
            print("Paire REFUSEE : damier non vu entierement dans les deux images")
    elif key in (ord("f"), ord("g")):
        if index > 0:
            print(f"Mise au point VERROUILLEE : {index} paires deja enregistrees avec la mise au point"
                  " actuelle. Pour la changer : videz calibration_images/left et right, puis relancez.")
        else:
            change_focus(caps, -5 if key == ord("f") else +5)
    elif key == ord("q"):
        break

for cap in caps:
    cap.release()
cv2.destroyAllWindows()
