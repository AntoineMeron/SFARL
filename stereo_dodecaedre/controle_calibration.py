"""
Contrôle chiffré de la calibration stéréo avec la planche ChArUco (même méthode que le suivi).

Montrer la planche aux deux caméras à plusieurs endroits : le bandeau affiche
  - l'écart vertical G/D des coins après rectification (doit être < 2 px) ;
  - la taille des cases mesurée en 3D (doit valoir CHARUCO_SQUARE_MM à ~0,15 mm près) ;
  - la distance de la planche.
Touches : m = noter la mesure courante    q = quitter (bilan dans le terminal)
"""

import cv2
import numpy as np

import reglages as R
from stereo_core import (StereoRig, charuco_square_mm, common_charuco, detect_charuco,
                         make_charuco_detector, triangulate)


def measure(rig, board, det_l, det_r):
    """(écart vertical max px, case mm, distance mm) ou None."""
    if det_l[0] is None or det_r[0] is None:
        return None
    ids, pl, pr = common_charuco(*det_l, *det_r)
    if len(ids) < 6:
        return None
    rl, rr = rig.rect(0, pl), rig.rect(1, pr)
    X = triangulate(rig.P[0], rig.P[1], rl, rr)
    return (float(np.max(np.abs(rl[:, 1] - rr[:, 1]))), charuco_square_mm(board, ids, X),
            float(np.linalg.norm(X.mean(axis=0))))


def main():
    rig = StereoRig(np.load("stereo_params.npz"), max_epipolar_error_px=1e9)
    board = R.charuco_board()
    detector = make_charuco_detector(board)
    caps = R.open_pair()
    results = []
    while True:
        frames = R.read_pair(caps)
        if frames[0] is None:
            break
        res = measure(rig, board, *[detect_charuco(detector, f) for f in frames])
        if res is None:
            verdict, color = "Planche non vue par les deux cameras", (0, 0, 255)
        else:
            ok = res[0] < 2.0 and abs(res[1] - R.CHARUCO_SQUARE_MM) < 0.15
            verdict = (f"{'OK' if ok else 'A VERIFIER'} : ecart vertical {res[0]:.2f} px (< 2) | "
                       f"case {res[1]:.2f} mm (attendu {R.CHARUCO_SQUARE_MM:g}) | distance {res[2]:.0f} mm")
            color = (0, 255, 0) if ok else (0, 165, 255)
        previews = [cv2.resize(f, (int(450 * f.shape[1] / f.shape[0]), 450)) for f in frames]
        view = cv2.hconcat(previews)
        cv2.putText(view, verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(view, verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Controle de la calibration", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("m") and res is not None:
            results.append(res)
            print(f"mesure {len(results)} : ecart vertical {res[0]:.2f} px, case {res[1]:.3f} mm, "
                  f"distance {res[2]:.0f} mm")
        elif key == ord("q"):
            break
    if results:
        r = np.array(results)
        print(f"\nBilan sur {len(r)} positions : ecart vertical max {r[:, 0].max():.2f} px, case "
              f"{r[:, 1].mean():.3f} mm (min {r[:, 1].min():.3f}, max {r[:, 1].max():.3f})")
    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
