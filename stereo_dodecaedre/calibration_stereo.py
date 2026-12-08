"""
Calibration de chaque caméra puis calibration stéréo, avec la planche ChArUco.

    python calibration_stereo.py      ->  stereo_params.npz

- les deux caméras peuvent avoir des résolutions différentes ;
- chaque coin ChArUco est identifié : les vues partielles sont utilisées, et les coins sont
  appariés gauche/droite par leur numéro (pas d'erreur d'ordre possible) ;
- modèle adapté aux webcams : pas de distorsion tangentielle ; fx = fy imposé seulement si
  l'estimation libre est absurde ; parmi k1k2k3 / k1k2 / k1, le plus précis qui reste
  valide sur TOUTE l'image ;
- une image (ou une paire) n'est écartée que si elle est nettement pire que les autres.
"""

import glob
import os

import cv2
import numpy as np

import reglages as R
from stereo_core import (charuco_object_points, common_charuco, detect_charuco,
                         distortion_is_invertible, make_charuco_detector)

FOLDER = "calibration_images"
MIN_CORNERS = 8                # coins par image pour la calibration individuelle
MIN_COMMON = 12                # coins communs par paire pour la calibration stéréo
MIN_VIEWS = 10
MAX_VIEW_ERROR_PX = 1.0        # seuil minimal ; écartée si > max(seuil, 2 x médiane)
MAX_PAIR_ERROR_PX = 1.5
OUTLIER_FACTOR = 2.0
MAX_ASPECT_DEVIATION = 0.03
MAX_INVALID_FRACTION = 0.005
BASE_FLAGS = cv2.CALIB_ZERO_TANGENT_DIST
DISTORTION_MODELS = [("k1 k2 k3", 0), ("k1 k2", cv2.CALIB_FIX_K3),
                     ("k1", cv2.CALIB_FIX_K2 + cv2.CALIB_FIX_K3)]


def invalid_fraction(K, dist, size, step=10):
    w, h = size
    y, x = np.mgrid[0:h:step, 0:w:step]
    pts = np.stack([x, y], -1).reshape(-1, 2).astype(np.float64)
    return float(1 - distortion_is_invertible(pts, K, dist).mean())


def detect_folder(side, board, detector):
    views, size = {}, None
    for path in sorted(glob.glob(os.path.join(FOLDER, side, "*.png"))):
        img = cv2.imread(path)
        size = (img.shape[1], img.shape[0])
        ids, pts = detect_charuco(detector, img)
        if ids is not None and len(ids) >= MIN_CORNERS:
            views[os.path.basename(path)] = (ids, pts)
        else:
            print(f"  {side}/{os.path.basename(path)} : planche non vue (ignoree)")
    return views, size


def run_calibration(board, views, names, size, flags, fix_aspect=False):
    obj = [charuco_object_points(board, views[n][0]).astype(np.float32) for n in names]
    img = [views[n][1].astype(np.float32).reshape(-1, 1, 2) for n in names]
    if fix_aspect:
        flags += cv2.CALIB_FIX_ASPECT_RATIO
    rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        obj, img, size, np.eye(3), None, flags=BASE_FLAGS + flags)
    return rms, K, dist, per_view.ravel()


def calibrate_camera(label, board, views, size):
    print(f"\n===== camera {label} ({size[0]}x{size[1]}) =====")
    names = sorted(views)
    print("Images utilisables :", len(names))
    if len(names) > 60:
        print("  ATTENTION : beaucoup d'images. Viennent-elles toutes de la MEME session (memes cameras,\n"
              "  meme ecart, meme mise au point) ? Sinon, relancer capture_charuco.py et archiver.")
    if len(names) < MIN_VIEWS:
        raise SystemExit(f"Pas assez d'images ({len(names)}, il en faut {MIN_VIEWS})")
    n0 = len(names)
    while True:                                   # images aberrantes (modèle robuste k1 k2)
        rms, K, dist, per_view = run_calibration(board, views, names, size, cv2.CALIB_FIX_K3)
        worst = int(np.argmax(per_view))
        if per_view[worst] <= max(MAX_VIEW_ERROR_PX, OUTLIER_FACTOR * np.median(per_view)) \
                or len(names) <= MIN_VIEWS:
            break
        print(f"  image ecartee : {names[worst]} (erreur {per_view[worst]:.2f} px)")
        del names[worst]
    if len(names) < 0.7 * n0:
        print(f"  ATTENTION : {n0 - len(names)} images ecartees sur {n0} (planche qui bouge, flou,"
              " mise au point changee ?)")
    print("  erreur par image (px) :", " ".join(f"{n[:-4]}:{e:.2f}" for n, e in zip(names, per_view)))

    fix_aspect = abs(K[0, 0] / K[1, 1] - 1) > MAX_ASPECT_DEVIATION
    candidates = []
    for name, flags in DISTORTION_MODELS:
        rms, K, dist, _ = run_calibration(board, views, names, size, flags, fix_aspect)
        note = ""
        if abs(K[0, 0] / K[1, 1] - 1) > MAX_ASPECT_DEVIATION:
            rms, K, dist, _ = run_calibration(board, views, names, size, flags, True)
            note = " (fx = fy impose : varier davantage les inclinaisons)"
        bad = invalid_fraction(K, dist, size)
        candidates.append((name, rms, bad, K, dist))
        print(f"  modele {name:9s} : RMS {rms:.3f} px, image hors modele {100 * bad:5.1f} %{note}")
    valid = [c for c in candidates if c[2] <= MAX_INVALID_FRACTION]
    if not valid:
        print("  ATTENTION : aucun modele valide partout -> ajouter des vues pres des bords")
    name, rms, bad, K, dist = min(valid, key=lambda c: c[1]) if valid else \
        min(candidates, key=lambda c: c[2])
    w, h = size
    if abs(K[0, 2] - w / 2) > 0.1 * w or abs(K[1, 2] - h / 2) > 0.1 * h:
        print(f"  ATTENTION : centre optique ({K[0, 2]:.0f}, {K[1, 2]:.0f}) loin du centre de l'image")
    print(f"  -> modele retenu : {name} | RMS {rms:.3f} px | f = {K[0, 0]:.0f} px")
    return K, dist, set(names)


def main():
    board = R.charuco_board()
    detector = make_charuco_detector(board)
    views_l, size_l = detect_folder("left", board, detector)
    views_r, size_r = detect_folder("right", board, detector)
    K_l, D_l, good_l = calibrate_camera("gauche", board, views_l, size_l)
    K_r, D_r, good_r = calibrate_camera("droite", board, views_r, size_r)

    # --- stéréo : coins communs, appariés par numéro ---
    pairs = []
    for name in sorted(good_l & good_r):
        ids, pl, pr = common_charuco(*views_l[name], *views_r[name])
        if len(ids) >= MIN_COMMON:
            pairs.append((name, charuco_object_points(board, ids).astype(np.float32),
                          pl.astype(np.float32).reshape(-1, 1, 2), pr.astype(np.float32).reshape(-1, 1, 2)))
    print(f"\nPaires avec au moins {MIN_COMMON} coins communs : {len(pairs)}")
    if len(pairs) < MIN_VIEWS:
        raise SystemExit("Pas assez de paires communes : montrer la planche aux DEUX cameras")
    n0, rejected = len(pairs), []
    while True:
        res = cv2.stereoCalibrateExtended(
            [p[1] for p in pairs], [p[2] for p in pairs], [p[3] for p in pairs],
            K_l, D_l, K_r, D_r, size_l, np.eye(3), np.zeros((3, 1)), flags=cv2.CALIB_FIX_INTRINSIC)
        rms, R_, T_ = res[0], res[5], res[6]
        err = np.asarray(res[-1]).reshape(len(pairs), -1).max(axis=1)
        worst = int(np.argmax(err))
        if err[worst] <= max(MAX_PAIR_ERROR_PX, OUTLIER_FACTOR * np.median(err)) or len(pairs) <= MIN_VIEWS:
            break
        print(f"  paire ecartee : {pairs[worst][0]} (erreur {err[worst]:.2f} px)")
        rejected.append(pairs[worst][0])
        del pairs[worst]
    print("Paires utilisees :", len(pairs))
    if len(rejected) > 0.2 * n0:
        print(f"ATTENTION : {len(rejected)} paires ecartees sur {n0}. Une camera a peut-etre bouge"
              " pendant la capture, ou la planche bougeait au moment de 's'.")
    if T_[0, 0] > 0:
        print("ATTENTION : la camera 'droite' est physiquement a GAUCHE. Echanger INDEX_LEFT / "
              "INDEX_RIGHT (et SIZE_ / FOCUS_) dans reglages.py, echanger les dossiers left/right, "
              "puis relancer.")

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K_l, D_l, K_r, D_r, size_l, R_, T_,
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    m1x, m1y = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, size_l, cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, size_l, cv2.CV_32FC1)
    np.savez("stereo_params.npz", K_left=K_l, dist_left=D_l, K_right=K_r, dist_right=D_r,
             R=R_, T=T_, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, map1x=m1x, map1y=m1y, map2x=m2x, map2y=m2y,
             image_size_left=np.array(size_l), image_size_right=np.array(size_r),
             charuco=np.array([*R.CHARUCO_SQUARES, R.CHARUCO_SQUARE_MM, R.CHARUCO_MARKER_MM]))
    print(f"\nErreur RMS stereo : {rms:.3f} px (viser < 1 px)")
    print(f"Baseline : {np.linalg.norm(T_):.2f} mm | angle entre les cameras : "
          f"{np.degrees(np.linalg.norm(cv2.Rodrigues(R_)[0])):.1f} deg")
    print("-> stereo_params.npz. Ensuite : python controle_calibration.py")


if __name__ == "__main__":
    main()
