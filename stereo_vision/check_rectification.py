"""
Contrôle de la calibration stéréo avec le damier.

Montrer le damier aux deux caméras (à plusieurs endroits et inclinaisons) :
le script affiche, comme le fera cube_height.py,
  - l'écart vertical G/D des coins après rectification (doit être < 2 px),
  - la taille des cases mesurée en 3D (doit valoir SQUARE_SIZE à ~0,1 mm près),
  - la distance du damier aux caméras.
En dessous : les images rectifiées avec des lignes horizontales (un même
point doit être sur la même ligne à gauche et à droite).

Touches : m = enregistrer la mesure courante dans le terminal    q = quitter
"""

import cv2
import numpy as np

from aruco_stereo import (
    chessboard_square_mm,
    detect_chessboard,
    rectify_points,
    triangulate_chessboard,
)
from camera_settings import CHECKERBOARD, SQUARE_SIZE, open_pair, read_pair

params = np.load("stereo_params.npz")
P1, P2 = params["P1"], params["P2"]

caps = open_pair()
results = []

while True:
    frame_left, frame_right = read_pair(caps)
    if frame_left is None:
        print("Erreur de lecture camera")
        break

    # --- Contrôle chiffré (même méthode que cube_height.py) ---
    cl, cr = detect_chessboard(frame_left, CHECKERBOARD), detect_chessboard(frame_right, CHECKERBOARD)
    if cl is None or cr is None:
        verdict, color, current = "Damier non vu dans les deux images", (0, 0, 255), None
    else:
        rl = rectify_points(cl, params["K_left"], params["dist_left"], params["R1"], P1)
        rr = rectify_points(cr, params["K_right"], params["dist_right"], params["R2"], P2)
        X, epi = triangulate_chessboard(P1, P2, rl, rr, max_epipolar_error_px=1e9)
        square = chessboard_square_mm(X, CHECKERBOARD)
        dist = float(np.linalg.norm(X.mean(axis=0)))
        ok = epi < 2.0 and abs(square - SQUARE_SIZE) < 0.15
        current = (epi, square, dist)
        verdict = (f"{'OK' if ok else 'A VERIFIER'} : ecart vertical {epi:.2f} px (< 2) | "
                   f"case {square:.2f} mm (attendu {SQUARE_SIZE:g}) | distance {dist:.0f} mm")
        color = (0, 255, 0) if ok else (0, 165, 255)

    # --- Images rectifiées avec lignes horizontales ---
    rectified_left = cv2.remap(frame_left, params["map1x"], params["map1y"], cv2.INTER_LINEAR)
    rectified_right = cv2.remap(frame_right, params["map2x"], params["map2y"], cv2.INTER_LINEAR)
    preview_height = 450
    previews = [cv2.resize(im, (int(preview_height * im.shape[1] / im.shape[0]), preview_height))
                for im in (rectified_left, rectified_right)]
    combined = cv2.hconcat(previews)
    for y in range(0, combined.shape[0], 30):
        cv2.line(combined, (0, y), (combined.shape[1], y), (0, 255, 0), 1)
    cv2.putText(combined, verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(combined, verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Controle de la calibration", combined)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("m") and current is not None:
        results.append(current)
        print(f"mesure {len(results)} : ecart vertical {current[0]:.2f} px, "
              f"case {current[1]:.3f} mm, distance {current[2]:.0f} mm")
    elif key == ord("q"):
        break

if results:
    r = np.array(results)
    print(f"\nBilan sur {len(r)} positions : ecart vertical max {r[:, 0].max():.2f} px, "
          f"case {r[:, 1].mean():.3f} mm (min {r[:, 1].min():.3f}, max {r[:, 1].max():.3f})")

for cap in caps:
    cap.release()
cv2.destroyAllWindows()
