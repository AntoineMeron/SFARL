"""
Calibration intrinsèque de chaque caméra puis calibration stéréo.

    python calibrate.py      ->  intrinsics.npz, stereo_params.npz

Robustesse :
- modèle adapté aux webcams : pixels carrés (fx = fy) et pas de distorsion
  tangentielle ; parmi k1k2k3 / k1k2 / k1, on garde le plus précis qui reste
  valide sur TOUTE l'image ;
- les images dont l'erreur de reprojection est anormale (flou, damier qui
  bouge, mauvaise détection) sont listées puis écartées ;
- l'ordre des coins du damier est remis dans le même sens à gauche et à
  droite (findChessboardCorners peut les numéroter à l'envers dans une des
  deux caméras, ce qui fausse complètement R et T).
"""

import glob
import os

import cv2
import numpy as np

from camera_settings import CHECKERBOARD, SQUARE_SIZE   # dimensions du damier

# Contraintes de base (webcams) : pas de distorsion tangentielle.
# fx = fy est imposé seulement si l'estimation libre est absurde (écart > 3 %).
BASE_FLAGS = cv2.CALIB_ZERO_TANGENT_DIST
MAX_ASPECT_DEVIATION = 0.03

# Modèles de distorsion essayés (du plus libre au plus contraint)
DISTORTION_MODELS = [
    ("k1 k2 k3", 0),
    ("k1 k2", cv2.CALIB_FIX_K3),
    ("k1", cv2.CALIB_FIX_K2 + cv2.CALIB_FIX_K3),
]
MAX_INVALID_FRACTION = 0.005   # part de l'image où le modèle peut être faux
# Une image (ou une paire) n'est écartée que si elle est NETTEMENT pire que les
# autres : erreur > max(seuil, OUTLIER_FACTOR x médiane). Un bruit uniforme sur
# toutes les images n'est pas un défaut d'image : on les garde toutes.
MAX_VIEW_ERROR_PX = 1.0        # seuil minimal, calibration individuelle
MAX_PAIR_ERROR_PX = 1.5        # seuil minimal, calibration stéréo
OUTLIER_FACTOR = 2.0
MIN_VIEWS = 10

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def detect_corners(filename):
    image = cv2.imread(filename)
    if image is None:
        return None, None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ret:
        return None, gray.shape[::-1]
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria), gray.shape[::-1]


def invalid_fraction(K, dist, image_size, step=10, tol_px=0.5):
    """Part de l'image où le modèle de distorsion n'est pas inversible."""
    w, h = image_size
    y, x = np.mgrid[0:h:step, 0:w:step]
    pts = np.stack([x, y], -1).reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    back, _ = cv2.projectPoints(np.c_[und, np.ones(len(und))],
                                np.zeros(3), np.zeros(3), K, dist)
    err = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
    return float(np.mean(err > tol_px))


def run_calibration(imgpoints, image_size, flags, fix_aspect=False):
    K0 = np.eye(3)  # seul le rapport fx/fy = 1 est utilisé (CALIB_FIX_ASPECT_RATIO)
    if fix_aspect:
        flags += cv2.CALIB_FIX_ASPECT_RATIO
    rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        [objp] * len(imgpoints), imgpoints, image_size, K0, None, flags=BASE_FLAGS + flags)
    return rms, K, dist, per_view.ravel()


def calibrate_camera(folder):
    print(f"\n===== {folder} =====")
    files, imgpoints, image_size = [], [], None
    for filename in sorted(glob.glob(folder + "/*.png")):
        corners, size = detect_corners(filename)
        image_size = size or image_size
        if corners is None:
            print("Mire non detectee :", filename)
            continue
        files.append(filename)
        imgpoints.append(corners)
    print("Nombre d'images valides :", len(files))
    if len(files) < MIN_VIEWS:
        raise RuntimeError("Pas assez d'images valides")
    n_detected = len(files)

    # 1) Écarter les images aberrantes (modèle robuste k1 k2)
    while True:
        rms, K, dist, per_view = run_calibration(imgpoints, image_size, cv2.CALIB_FIX_K3)
        worst = int(np.argmax(per_view))
        limit = max(MAX_VIEW_ERROR_PX, OUTLIER_FACTOR * float(np.median(per_view)))
        if per_view[worst] <= limit or len(files) <= MIN_VIEWS:
            break
        print(f"  image ecartee : {os.path.basename(files[worst])} "
              f"(erreur {per_view[worst]:.2f} px)")
        del files[worst], imgpoints[worst]

    if len(files) < 0.7 * n_detected:
        print(f"  ATTENTION : {n_detected - len(files)} images ecartees sur {n_detected}. Causes"
              " habituelles : mise au point changee pendant la capture (touches f/g), damier qui"
              " bouge au moment de 's', flou, damier pas plan. Refaire la capture.")
    print("  erreur par image (px) :",
          " ".join(f"{os.path.basename(f)[:-4]}:{e:.2f}" for f, e in zip(files, per_view)))
    if np.median(per_view) > MAX_VIEW_ERROR_PX:
        print("  ATTENTION : TOUTES les images sont imprecises -> probleme systematique :"
              " autofocus, flou de bouge, damier pas plan, ou SQUARE_SIZE / CHECKERBOARD faux")

    # 2) Pixels carrés ? (une webcam a fx ~ fy ; un gros écart = vues trop peu variées)
    ratio = K[0, 0] / K[1, 1]
    fix_aspect = abs(ratio - 1) > MAX_ASPECT_DEVIATION
    print(f"  fx/fy = {ratio:.3f}" + ("  -> absurde : on impose fx = fy (variez davantage"
                                       " les inclinaisons du damier)" if fix_aspect else ""))
    if fix_aspect:
        rms, K, dist, per_view = run_calibration(imgpoints, image_size, cv2.CALIB_FIX_K3, True)

    # 3) Choix du modèle de distorsion
    candidates = []
    for name, flags in DISTORTION_MODELS:
        rms, K, dist, _ = run_calibration(imgpoints, image_size, flags, fix_aspect)
        note = ""
        if abs(K[0, 0] / K[1, 1] - 1) > MAX_ASPECT_DEVIATION:   # vérifié pour CHAQUE modèle
            note = f" (fx/fy {K[0, 0] / K[1, 1]:.3f} absurde -> fx = fy impose)"
            rms, K, dist, _ = run_calibration(imgpoints, image_size, flags, True)
        bad = invalid_fraction(K, dist, image_size)
        candidates.append((name, rms, bad, K, dist))
        print(f"  modele {name:12s} : RMS {rms:.3f} px, image hors modele {100 * bad:5.1f} %{note}")
    w, h = image_size

    valid = [c for c in candidates if c[2] <= MAX_INVALID_FRACTION]
    if valid:
        name, rms, bad, K, dist = min(valid, key=lambda c: c[1])
    else:
        print("  ATTENTION : aucun modele valide partout -> ajouter des vues"
              " du damier pres des bords et des coins")
        name, rms, bad, K, dist = min(candidates, key=lambda c: c[2])
    print(f"  -> modele retenu : {name}")

    cx, cy = K[0, 2], K[1, 2]
    if abs(cx - w / 2) > 0.1 * w or abs(cy - h / 2) > 0.1 * h:
        print(f"  ATTENTION : centre optique ({cx:.0f}, {cy:.0f}) loin du centre de l'image"
              f" ({w / 2:.0f}, {h / 2:.0f}) -> varier davantage les inclinaisons du damier")
    print("\nErreur RMS :", rms, "(viser < 0.5 px)")
    print("\nMatrice intrinseque K :\n", K)
    print("\nDistorsion :\n", dist)
    return K, dist, image_size, {os.path.basename(f) for f in files}


def board_rotation(corners, K, dist):
    ok, rvec, _ = cv2.solvePnP(objp, corners, K, dist)
    return cv2.Rodrigues(rvec)[0]


def angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


# ---------------------------------------------------------------------------
# Calibration indépendante
# ---------------------------------------------------------------------------
K_left, dist_left, size_left, good_left = calibrate_camera("calibration_images/left")
K_right, dist_right, size_right, good_right = calibrate_camera("calibration_images/right")

if size_left != size_right:
    raise RuntimeError("Les resolutions des deux cameras sont differentes")

np.savez("intrinsics.npz", K_left=K_left, dist_left=dist_left,
         K_right=K_right, dist_right=dist_right, image_size=size_left)
print("\nCalibration individuelle terminee !")

# ---------------------------------------------------------------------------
# Paires stéréo (mêmes noms de fichiers à gauche et à droite)
# ---------------------------------------------------------------------------
names = sorted(good_left & good_right)
pairs = []
for name in names:
    cl, _ = detect_corners(os.path.join("calibration_images/left", name))
    cr, _ = detect_corners(os.path.join("calibration_images/right", name))
    if cl is not None and cr is not None:
        pairs.append([name, cl, cr])
print("\nPaires valides :", len(pairs))

# Remise dans le même ordre des coins : la rotation gauche -> droite doit être
# la même pour toutes les paires ; on garde, pour chaque paire, l'ordre des
# coins de droite (normal ou inversé) qui donne la rotation la plus cohérente.
rel = []
for name, cl, cr in pairs:
    Rl = board_rotation(cl, K_left, dist_left)
    rel.append([board_rotation(c, K_right, dist_right) @ Rl.T for c in (cr, cr[::-1])])
ref = rel[0][0]
for _ in range(3):
    choice = [int(angle_deg(ref, r[1]) < angle_deg(ref, r[0])) for r in rel]
    U, _, Vt = np.linalg.svd(sum(r[c] for r, c in zip(rel, choice)))
    ref = U @ Vt
for p, c in zip(pairs, choice):
    if c:
        p[2] = p[2][::-1].copy()
        print(f"  paire {p[0]} : coins de droite remis dans le bon ordre")

# Calibration stéréo, en écartant les paires aberrantes
n_pairs_total = len(pairs)
rejected_names = []
while True:
    res = cv2.stereoCalibrateExtended(
        [objp] * len(pairs), [p[1] for p in pairs], [p[2] for p in pairs],
        K_left, dist_left, K_right, dist_right, size_left,
        np.eye(3), np.zeros((3, 1)), flags=cv2.CALIB_FIX_INTRINSIC)
    retval, K_left, dist_left, K_right, dist_right, R, T, E, F = res[:9]
    err = np.asarray(res[-1]).reshape(len(pairs), -1).max(axis=1)   # erreur par paire
    worst = int(np.argmax(err))
    if err[worst] <= max(MAX_PAIR_ERROR_PX, OUTLIER_FACTOR * float(np.median(err))) \
            or len(pairs) <= MIN_VIEWS:
        break
    print(f"  paire ecartee : {pairs[worst][0]} (erreur {err[worst]:.2f} px)")
    rejected_names.append(pairs[worst][0])
    del pairs[worst]
print("Paires utilisees :", len(pairs))
if len(rejected_names) > 0.2 * n_pairs_total:
    print(f"\nATTENTION : {len(rejected_names)} paires ecartees sur {n_pairs_total}"
          f" (a partir de {min(rejected_names)}). Une camera a tres probablement BOUGE"
          " pendant la capture (choc, rotation, ou mise au point changee avec f/g)."
          " La calibration ne correspond peut-etre plus a la position ACTUELLE des"
          " cameras : refaire la capture sans toucher aux cameras.")

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    K_left, dist_left, K_right, dist_right, size_left, R, T,
    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

map1x, map1y = cv2.initUndistortRectifyMap(K_left, dist_left, R1, P1, size_left, cv2.CV_32FC1)
map2x, map2y = cv2.initUndistortRectifyMap(K_right, dist_right, R2, P2, size_left, cv2.CV_32FC1)

np.savez(
    "stereo_params.npz",
    K_left=K_left, dist_left=dist_left,
    K_right=K_right, dist_right=dist_right,
    R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
    map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y,
    image_size=size_left,
)

print("\nErreur RMS stereo :", retval, "(viser < 1 px)")
print("\nRotation R :\n", R)
print("\nTranslation T :\n", T)
print("\nBaseline :", np.linalg.norm(T), "mm")
if retval > 1.0:
    print("\nATTENTION : erreur stereo elevee. Verifier que les cameras n'ont pas bouge"
          " pendant la capture et que le damier etait immobile a chaque 's'.")
