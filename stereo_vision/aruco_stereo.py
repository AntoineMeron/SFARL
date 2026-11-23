"""
Outils de stéréo pour des marqueurs ArUco (sans accès caméra).

Toutes les fonctions travaillent en coordonnées RECTIFIÉES, avec les
matrices de projection P1, P2 de stereoRectify. Deux façons d'y arriver :
  - "remap"  : on rectifie les images (cv2.remap) puis on détecte ;
  - "points" : on détecte sur les images BRUTES puis on rectifie seulement
               les coins (rectify_points). Champ de vision complet, plus
               rapide, pas d'interpolation de l'image.

Les points 3D obtenus sont exprimés dans le repère de la caméra gauche
RECTIFIÉE (repère tourné de R1 par rapport à la caméra gauche réelle),
en millimètres (unité de SQUARE_SIZE lors de la calibration).
Pour des distances / hauteurs, cette rotation n'a aucune importance.

Ordre des coins ArUco (convention OpenCV), vu de face :
    0 = haut-gauche, 1 = haut-droite, 2 = bas-droite, 3 = bas-gauche
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Détection
# ---------------------------------------------------------------------------

def make_detector(dictionary_id=cv2.aruco.DICT_4X4_50):
    """
    Crée un détecteur ArUco avec raffinement sub-pixel des coins.

    Compatible OpenCV >= 4.7 (ArucoDetector) et anciennes versions.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)

    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:  # OpenCV < 4.7
        params = cv2.aruco.DetectorParameters_create()

    # Le sub-pixel est indispensable : 1 px d'erreur de disparité
    # = plusieurs mm d'erreur en profondeur.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, params)

        def detect(gray):
            return detector.detectMarkers(gray)
    else:
        def detect(gray):
            return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

    return detect


def detect_markers(detect, image):
    """
    Retourne un dict {id: coins (4, 2) float64}.

    Si un même ID est vu plusieurs fois (ne devrait pas arriver), il est
    ignoré pour éviter un mauvais appariement gauche/droite.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detect(gray)

    result = {}
    if ids is None:
        return result

    ids = ids.flatten().tolist()
    for marker_id, c in zip(ids, corners):
        if ids.count(marker_id) > 1:
            continue
        result[int(marker_id)] = c.reshape(4, 2).astype(np.float64)

    return result


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------

@dataclass
class StereoMarker:
    marker_id: int
    corners_3d: np.ndarray          # (4, 3) en mm
    corners_left: np.ndarray        # (4, 2) px
    corners_right: np.ndarray       # (4, 2) px
    epipolar_error_px: float        # max |y_gauche - y_droite|
    measured_side_mm: float         # côté moyen mesuré en 3D

    @property
    def center(self):
        return self.corners_3d.mean(axis=0)


def triangulate(P1, P2, pts_left, pts_right):
    """pts_* : (N, 2). Retourne (N, 3)."""
    pts_left = np.asarray(pts_left, dtype=np.float64).reshape(-1, 2).T
    pts_right = np.asarray(pts_right, dtype=np.float64).reshape(-1, 2).T
    X = cv2.triangulatePoints(P1, P2, pts_left, pts_right)
    return (X[:3] / X[3]).T


def rectify_points(points, K, dist, R_rect, P_rect):
    """Coins détectés sur l'image brute (N, 2) -> coordonnées rectifiées (N, 2)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, dist, R=R_rect, P=P_rect).reshape(-1, 2)


def distortion_is_invertible(points, K, dist, tol_px=0.5):
    """
    Vrai pour chaque point si le modèle de distorsion est inversible là :
    undistort puis re-projection doit redonner le point de départ.
    Avec un k3 fort (calibration sans mire près des bords), le modèle
    « diverge » en périphérie et donne des positions 3D fausses.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    back, _ = cv2.projectPoints(np.c_[n, np.ones(len(n))], np.zeros(3), np.zeros(3), K, dist)
    return np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1) < tol_px


def detect_chessboard(image, pattern, fast=True):
    """
    Coins intérieurs du damier (N, 2) en sub-pixel (pleine résolution), ou None.

    fast=True : recherche sur l'image réduite de moitié avec CALIB_CB_FAST_CHECK
    (quelques ms quand le damier est absent, au lieu de parfois 1 s), puis
    affinage sub-pixel sur l'image pleine résolution : même précision.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        ok, corners = cv2.findChessboardCorners(small, pattern, flags + cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            return None
        corners = corners * 2.0 + 0.5        # pixel de l'image réduite -> pleine résolution
    else:
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
        if not ok:
            return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(np.float64)


def chessboard_square_mm(X, pattern):
    """Côté moyen des cases (mm) à partir des coins triangulés (contrôle d'échelle)."""
    grid = np.asarray(X).reshape(pattern[1], pattern[0], 3)
    return float(np.mean(np.r_[np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
                               np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()]))


def triangulate_chessboard(P1, P2, corners_left, corners_right,
                           max_epipolar_error_px=3.0):
    """
    Triangule les coins du damier (coordonnées rectifiées).

    findChessboardCorners peut numéroter les coins dans l'ordre inverse
    d'une image à l'autre : on garde l'ordre qui respecte la contrainte
    épipolaire (même ligne y dans les deux images rectifiées).
    Retourne (points (N, 3), erreur épipolaire px) ou (None, erreur).
    """
    best = None
    for cr in (corners_right, corners_right[::-1]):
        epi = float(np.max(np.abs(corners_left[:, 1] - cr[:, 1])))
        if best is None or epi < best[0]:
            best = (epi, cr)
    epi, cr = best
    if epi > max_epipolar_error_px or np.any(corners_left[:, 0] - cr[:, 0] <= 0):
        return None, epi
    return triangulate(P1, P2, corners_left, cr), epi


def triangulate_markers(P1, P2, markers_left, markers_right,
                        max_epipolar_error_px=3.0, rejected=None):
    """
    Triangule tous les marqueurs vus par les deux caméras.

    Un marqueur dont les coins ne sont pas sur la même ligne dans les
    deux images (après rectification) est rejeté : c'est le signe d'une
    mauvaise détection ou d'une désynchronisation des deux caméras
    (objet en mouvement entre les deux captures).
    """
    result = {}
    for marker_id in sorted(set(markers_left) & set(markers_right)):
        cl = markers_left[marker_id]
        cr = markers_right[marker_id]

        epi = float(np.max(np.abs(cl[:, 1] - cr[:, 1])))
        if epi > max_epipolar_error_px:
            if rejected is not None:
                rejected[marker_id] = f"ecart vertical G/D {epi:.1f} px" + (
                    " -> la calibration ne correspond plus aux cameras" if epi > 15 else "")
            continue

        # Disparité positive obligatoire (point devant les caméras)
        if np.any(cl[:, 0] - cr[:, 0] <= 0):
            if rejected is not None:
                rejected[marker_id] = "disparite negative (cameras G/D inversees ?)"
            continue

        X = triangulate(P1, P2, cl, cr)
        sides = np.linalg.norm(X - np.roll(X, -1, axis=0), axis=1)

        result[marker_id] = StereoMarker(
            marker_id=marker_id,
            corners_3d=X,
            corners_left=cl,
            corners_right=cr,
            epipolar_error_px=epi,
            measured_side_mm=float(sides.mean()),
        )
    return result


# ---------------------------------------------------------------------------
# Géométrie : plan de référence (damier / peau)
# ---------------------------------------------------------------------------

@dataclass
class Plane:
    point: np.ndarray    # un point du plan
    normal: np.ndarray   # normale unitaire, orientée VERS les caméras

    def signed_distance(self, X):
        return float(np.dot(np.asarray(X) - self.point, self.normal))


def fit_plane(points, camera_center=np.zeros(3)):
    """
    Plan aux moindres carrés (SVD). La normale est orientée vers la
    caméra : un objet posé au-dessus du fantôme a une hauteur > 0.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 3:
        raise ValueError("Il faut au moins 3 points pour un plan")

    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid)
    normal = vt[2]

    if np.dot(camera_center - centroid, normal) < 0:
        normal = -normal

    return Plane(point=centroid, normal=normal)


def plane_from_markers(stereo_markers, reference_ids, marker_thickness_mm=0.0):
    """
    Plan de la surface du fantôme à partir des marqueurs de référence
    collés à plat dessus. Retourne None si aucun n'est visible.

    marker_thickness_mm : épaisseur du support du marqueur (papier
    cartonné, plastique...) ; le plan est redescendu d'autant.
    """
    pts = [stereo_markers[i].corners_3d for i in reference_ids if i in stereo_markers]
    if not pts:
        return None

    plane = fit_plane(np.vstack(pts))
    plane.point = plane.point - marker_thickness_mm * plane.normal
    return plane


# ---------------------------------------------------------------------------
# Pose complète du cube (modèle 3D connu) et aiguille
# ---------------------------------------------------------------------------

def cube_model(first_id, edge_mm, marker_mm):
    """
    Coins 3D (mm) des marqueurs dans le repère du cube, IDENTIQUE à
    cube_board() de poc_tracking_aruco.py (autre groupe) :
        id first+0 : face +Z (dessus)      id first+1 : +X    id first+2 : -X
        id first+3 : +Y                    id first+4 : -Y
    La face -Z (dessous) porte la fixation de l'aiguille. Origine au
    centre du cube. Coins dans l'ordre ArUco : HG, HD, BD, BG.
    """
    h, m = edge_mm / 2, marker_mm / 2
    faces = [
        ((0, 0, h), (1, 0, 0), (0, 1, 0)),
        ((h, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-h, 0, 0), (0, -1, 0), (0, 0, 1)),
        ((0, h, 0), (-1, 0, 0), (0, 0, 1)),
        ((0, -h, 0), (1, 0, 0), (0, 0, 1)),
    ]
    model = {}
    for k, (c, u, v) in enumerate(faces):
        c, u, v = np.array(c, float), np.array(u, float), np.array(v, float)
        model[first_id + k] = np.array([c - m * u + m * v, c + m * u + m * v,
                                        c + m * u - m * v, c - m * u - m * v])
    return model


def rigid_fit(model_pts, measured_pts):
    """
    Kabsch : R, t tels que measured ~ R @ model + t. Retourne (R, t, rms mm).
    En stéréo on a des points 3D : pas d'ambiguïté même avec une seule face
    (contrairement à solvePnP en monoculaire).
    """
    A = np.asarray(model_pts, float).reshape(-1, 3)
    B = np.asarray(measured_pts, float).reshape(-1, 3)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1))))
    return R, t, rms


@dataclass
class CubePose:
    R: np.ndarray            # repère cube -> repère caméra rectifiée
    t: np.ndarray            # position du centre du cube (mm)
    rms_mm: float            # écart modèle / mesure
    used_ids: list

    def to_cam(self, p_cube):
        return self.R @ np.asarray(p_cube, float) + self.t


def estimate_cube_pose(stereo_markers, model, max_rms_mm=1.0):
    """
    Pose du cube à partir de tous ses marqueurs triangulés. Un marqueur
    aberrant (mal collé, mal détecté) est retiré tant que l'écart
    modèle/mesure dépasse max_rms_mm.
    """
    ids = [i for i in model if i in stereo_markers]
    while ids:
        R, t, rms = rigid_fit(np.vstack([model[i] for i in ids]),
                              np.vstack([stereo_markers[i].corners_3d for i in ids]))
        if rms <= max_rms_mm:
            return CubePose(R, t, rms, ids)
        if len(ids) == 1:
            return None
        res = [np.sqrt(np.mean(np.sum((model[i] @ R.T + t - stereo_markers[i].corners_3d) ** 2,
                                      axis=1))) for i in ids]
        ids.pop(int(np.argmax(res)))
    return None


def cube_vertices(edge_mm):
    """Les 8 sommets du cube dans son repère (origine au centre)."""
    h = edge_mm / 2
    return np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float)


def cube_heights(plane, pose, edge_mm):
    """
    Hauteurs (mm) au-dessus du plan de référence :
      - center : centre du cube ;
      - bottom : point le plus BAS du cube (0 si le cube est posé sur le plan,
                 quelle que soit la face posée ; = épaisseur d'une cale) ;
      - top    : point le plus haut.
    """
    d = [plane.signed_distance(v) for v in cube_vertices(edge_mm) @ pose.R.T + pose.t]
    return {"center": plane.signed_distance(pose.t), "bottom": min(d), "top": max(d)}


NEEDLE_AXIS_CUBE = np.array([0.0, 0.0, -1.0])   # l'aiguille sort de la face -Z


@dataclass
class NeedleState:
    height_mm: float             # hauteur du centre du cube au-dessus de la peau
    tilt_deg: float              # angle aiguille / normale à la peau (0 = verticale)
    center_to_skin_mm: float     # distance le long de l'axe : centre du cube -> peau
    entry_point: np.ndarray      # point d'entrée de l'axe sur la peau
    direction: np.ndarray        # direction de l'aiguille (vers la pointe)


def needle_state(plane, pose):
    """Intersection de l'axe de l'aiguille avec le plan de la peau."""
    d = pose.R @ NEEDLE_AXIS_CUBE
    h = plane.signed_distance(pose.t)
    cos_t = float(-np.dot(d, plane.normal))     # > 0 si l'aiguille pointe vers la peau
    if cos_t < 0.1:                             # aiguille presque parallèle à la peau
        return None
    s = h / cos_t
    return NeedleState(height_mm=h, tilt_deg=float(np.degrees(np.arccos(min(cos_t, 1.0)))),
                       center_to_skin_mm=s, entry_point=pose.t + s * d, direction=d)


def needle_depth(state, center_to_tip_mm):
    """
    Longueur d'aiguille enfoncée (le long de l'axe) et profondeur verticale
    de la pointe sous la peau. center_to_tip_mm = distance centre du cube ->
    pointe, le long de l'axe (= demi-arête + longueur d'aiguille qui dépasse).
    """
    inserted = center_to_tip_mm - state.center_to_skin_mm
    vertical = inserted * np.cos(np.radians(state.tilt_deg))
    return inserted, vertical


# ---------------------------------------------------------------------------
# Lissage temporel
# ---------------------------------------------------------------------------

@dataclass
class MedianFilter:
    """Médiane glissante : robuste aux valeurs aberrantes ponctuelles."""
    size: int = 9
    values: list = field(default_factory=list)

    def update(self, value):
        self.values.append(value)
        if len(self.values) > self.size:
            self.values.pop(0)
        return float(np.median(self.values))

    def reset(self):
        self.values.clear()
