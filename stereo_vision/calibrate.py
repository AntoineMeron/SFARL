import cv2
import numpy as np
import glob

CHECKERBOARD = (7, 6)  #faire -1 sur les lignes et les colonnes du damier
SQUARE_SIZE = 20

# Coordonnées 3D du damier
objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# Modèles de distorsion essayés (du plus libre au plus contraint)
DISTORTION_MODELS = [
    ("k1 k2 k3", 0),
    ("k1 k2", cv2.CALIB_FIX_K3),
    ("k1", cv2.CALIB_FIX_K2 + cv2.CALIB_FIX_K3),
]
MAX_INVALID_FRACTION = 0.005   # part de l'image où le modèle peut être faux


def invalid_fraction(K, dist, image_size, step=10, tol_px=0.5):
    """
    Part de l'image où le modèle de distorsion n'est pas inversible :
    undistort puis re-projection ne redonne pas le pixel de départ.
    """
    w, h = image_size
    y, x = np.mgrid[0:h:step, 0:w:step]
    pts = np.stack([x, y], -1).reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    back, _ = cv2.projectPoints(np.c_[und, np.ones(len(und))],
                                np.zeros(3), np.zeros(3), K, dist)
    err = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
    return float(np.mean(err > tol_px))


def calibrate_camera(folder):

    objpoints = []
    imgpoints = []

    images = sorted(glob.glob(folder + "/*.png"))

    image_size = None

    for filename in images:

        image = cv2.imread(filename)

        if image is None:
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        image_size = gray.shape[::-1]

        ret, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD,
            None
        )

        if ret:

            corners_refined = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            objpoints.append(objp)
            imgpoints.append(corners_refined)

            print("Mire detectee :", filename)

        else:
            print("Mire non detectee :", filename)

    print("Nombre d'images valides :", len(objpoints))

    if len(objpoints) < 10:
        raise RuntimeError("Pas assez d'images valides")

    # Calibration : on essaie plusieurs modèles de distorsion et on garde
    # le plus précis parmi ceux qui restent valides sur TOUTE l'image.
    # (Un k3 trop libre peut faire « replier » le modèle dans les coins :
    # les points y sont alors faux, même si l'erreur RMS est bonne.)
    candidates = []
    for name, flags in DISTORTION_MODELS:
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpoints,
            imgpoints,
            image_size,
            None,
            None,
            flags=flags
        )
        bad = invalid_fraction(K, dist, image_size)
        candidates.append((name, rms, bad, K, dist))
        print(f"  modele {name:12s} : RMS {rms:.3f} px, image hors modele {100 * bad:5.1f} %")

    valid = [c for c in candidates if c[2] <= MAX_INVALID_FRACTION]
    if valid:
        name, rms, bad, K, dist = min(valid, key=lambda c: c[1])
    else:
        print("  ATTENTION : aucun modele valide partout -> ajouter des vues"
              " du damier pres des bords et des coins")
        name, rms, bad, K, dist = min(candidates, key=lambda c: c[2])
    print(f"  -> modele retenu : {name}")

    print("\nErreur RMS :", rms)
    print("\nMatrice intrinseque K :\n", K)
    print("\nDistorsion :\n", dist)

    return K, dist, image_size


# Calibration indépendante
K_left, dist_left, size_left = calibrate_camera(
    "calibration_images/left"
)

K_right, dist_right, size_right = calibrate_camera(
    "calibration_images/right"
)

if size_left != size_right:
    raise RuntimeError("Les resolutions des deux cameras sont differentes")

np.savez(
    "intrinsics.npz",
    K_left=K_left,
    dist_left=dist_left,
    K_right=K_right,
    dist_right=dist_right,
    image_size=size_left
)

print("\nCalibration individuelle terminee !")

# Chargement des images
import glob

objpoints = []
imgpoints_left = []
imgpoints_right = []

left_images = sorted(
    glob.glob("calibration_images/left/*.png")
)

right_images = sorted(
    glob.glob("calibration_images/right/*.png")
)

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

for left_file, right_file in zip(left_images, right_images):

    img_left = cv2.imread(left_file)
    img_right = cv2.imread(right_file)

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    ret_left, corners_left = cv2.findChessboardCorners(
        gray_left, CHECKERBOARD, None
    )

    ret_right, corners_right = cv2.findChessboardCorners(
        gray_right, CHECKERBOARD, None
    )

    # On conserve uniquement les paires valides
    if ret_left and ret_right:

        corners_left = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1), criteria
        )

        corners_right = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)

print("Paires valides :", len(objpoints))

# Calibration stereo
retval, K_left, dist_left, K_right, dist_right, R, T, E, F = (
    cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        K_left,
        dist_left,
        K_right,
        dist_right,
        size_left,
        flags=cv2.CALIB_FIX_INTRINSIC
    )
)

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    K_left,
    dist_left,
    K_right,
    dist_right,
    size_left,
    R,
    T,
    flags=cv2.CALIB_ZERO_DISPARITY,
    alpha=0
)

map1x, map1y = cv2.initUndistortRectifyMap(
    K_left, dist_left, R1, P1,
    size_left, cv2.CV_32FC1
)

map2x, map2y = cv2.initUndistortRectifyMap(
    K_right, dist_right, R2, P2,
    size_left, cv2.CV_32FC1
)

np.savez(
    "stereo_params.npz",

    K_left=K_left,
    dist_left=dist_left,

    K_right=K_right,
    dist_right=dist_right,

    R=R,
    T=T,

    R1=R1,
    R2=R2,

    P1=P1,
    P2=P2,

    Q=Q,

    map1x=map1x,
    map1y=map1y,

    map2x=map2x,
    map2y=map2y,

    image_size=size_left
)

print("\nErreur RMS stereo :", retval)
print("\nRotation R :\n", R)
print("\nTranslation T :\n", T)
print("\nBaseline :", np.linalg.norm(T), "mm")