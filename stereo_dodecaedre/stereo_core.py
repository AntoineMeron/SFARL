"""
Outils de stéréovision (sans accès caméra), unités : millimètres.

Principe (identique au cube ArUco, validé sur la branche stereo-aruco-cube) :
  1. coins détectés sur les images BRUTES de chaque caméra ;
  2. rectification des seuls coins (cv2.undistortPoints avec R1/P1, R2/P2) :
     champ complet, pas d'interpolation de l'image ;
  3. contrôle épipolaire (même ligne y à gauche et à droite) et triangulation ;
  4. pose d'un objet = ajustement 3D-3D (Kabsch) des coins triangulés sur son
     modèle (dodécaèdre, plaque...) : pas d'ambiguïté, même avec une seule face.

Les points 3D sont dans le repère de la caméra gauche RECTIFIÉE ; R1 permet de
revenir au repère de la caméra gauche réelle (X_gauche = R1^T X_rectifié).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Détection et rectification
# ---------------------------------------------------------------------------

def markers_to_dict(corners, ids):
    """Sortie de detectMarkers -> {id: coins (4, 2)}. Un id vu deux fois est ignoré."""
    result = {}
    if ids is None:
        return result
    ids = np.asarray(ids).ravel().tolist()
    for marker_id, c in zip(ids, corners):
        if ids.count(marker_id) == 1:
            result[int(marker_id)] = np.asarray(c, np.float64).reshape(4, 2)
    return result


def rectify_points(points, K, dist, R_rect, P_rect):
    """Points de l'image brute (N, 2) -> coordonnées rectifiées (N, 2)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, dist, R=R_rect, P=P_rect).reshape(-1, 2)


def distortion_is_invertible(points, K, dist, tol_px=0.5):
    """
    Vrai pour chaque point si le modèle de distorsion est inversible là
    (undistort puis re-projection redonne le point). Faux en périphérie quand
    la calibration n'avait pas de vues près des bords : les points y seraient faux.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    back, _ = cv2.projectPoints(np.c_[n, np.ones(len(n))], np.zeros(3), np.zeros(3), K, dist)
    return np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1) < tol_px


def triangulate(P1, P2, pts_left, pts_right):
    """pts_* : (N, 2) rectifiés. Retourne (N, 3) en mm."""
    X = cv2.triangulatePoints(P1, P2, np.asarray(pts_left, np.float64).reshape(-1, 2).T,
                              np.asarray(pts_right, np.float64).reshape(-1, 2).T)
    return (X[:3] / X[3]).T


class StereoRig:
    """Calibration stéréo (stereo_params.npz) et opérations associées."""

    def __init__(self, params, max_epipolar_error_px=5.0):
        p = {k: params[k] for k in params.files} if hasattr(params, "files") else dict(params)
        self.p = p
        self.K = [p["K_left"], p["K_right"]]
        self.D = [p["dist_left"], p["dist_right"]]
        self.R_rect = [p["R1"], p["R2"]]
        self.P = [p["P1"], p["P2"]]
        self.R, self.T = p["R"], p["T"].reshape(3)            # gauche -> droite, T en mm
        self.f = float(self.P[0][0, 0])
        self.baseline = float(abs(self.P[1][0, 3] / self.P[1][0, 0]))
        self.max_epi = max_epipolar_error_px

    def valid(self, side, pts):
        return bool(np.all(distortion_is_invertible(pts, self.K[side], self.D[side])))

    def rect(self, side, pts):
        return rectify_points(pts, self.K[side], self.D[side], self.R_rect[side], self.P[side])

    def rect_to_left(self, X):
        """Points (N, 3) du repère gauche rectifié -> repère de la caméra gauche réelle."""
        return np.asarray(X) @ self.R_rect[0]

    def right_to_left(self):
        """Transformation 4x4 (mm) repère caméra droite -> repère caméra gauche."""
        T = np.eye(4)
        T[:3, :3] = self.R.T
        T[:3, 3] = -self.R.T @ self.T
        return T

    def triangulate_markers(self, markers_left, markers_right, rejected=None):
        """
        Triangule les marqueurs vus par les deux caméras. Rejette (avec la raison dans
        `rejected`) ceux hors du modèle de distorsion, hors ligne épipolaire, ou à
        disparité négative.
        """
        if rejected is None:
            rejected = {}
        result = {}
        for i in sorted(set(markers_left) | set(markers_right)):
            if i not in markers_right:
                rejected[i] = "vu seulement a GAUCHE"
                continue
            if i not in markers_left:
                rejected[i] = "vu seulement a DROITE"
                continue
            cl_raw, cr_raw = markers_left[i], markers_right[i]
            if not (self.valid(0, cl_raw) and self.valid(1, cr_raw)):
                rejected[i] = "bord d'image (hors modele de distorsion)"
                continue
            cl, cr = self.rect(0, cl_raw), self.rect(1, cr_raw)
            epi = float(np.max(np.abs(cl[:, 1] - cr[:, 1])))
            if epi > self.max_epi:
                rejected[i] = f"ecart vertical G/D {epi:.1f} px" + (
                    " -> la calibration ne correspond plus aux cameras" if epi > 15 else "")
                continue
            if np.any(cl[:, 0] - cr[:, 0] <= 0):
                rejected[i] = "disparite negative (cameras G/D inversees ?)"
                continue
            X = triangulate(self.P[0], self.P[1], cl, cr)
            result[i] = StereoMarker(i, X, float(np.linalg.norm(X - np.roll(X, -1, axis=0), axis=1).mean()),
                                     epi)
        return result

    def point_covariance(self, X_rect, sigma_px):
        """Covariance (mm², repère gauche rectifié) d'un point triangulé : latéral σ·Z/f,
        profondeur σ·Z²/(f·B) (en pratique 2 à 3 fois plus que le latéral à 25 cm)."""
        Z = float(X_rect[2])
        s_lat = sigma_px * Z / self.f
        s_dep = sigma_px * Z * Z / (self.f * self.baseline)
        return np.diag([s_lat ** 2, s_lat ** 2, s_dep ** 2])


@dataclass
class StereoMarker:
    marker_id: int
    corners_3d: np.ndarray        # (4, 3) mm, repère gauche rectifié
    measured_side_mm: float
    epipolar_error_px: float

    @property
    def center(self):
        return self.corners_3d.mean(axis=0)


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

@dataclass
class Plane:
    point: np.ndarray
    normal: np.ndarray            # unitaire, orientée vers les caméras

    def signed_distance(self, X):
        return float(np.dot(np.asarray(X) - self.point, self.normal))


def fit_plane(points, camera_center=np.zeros(3)):
    """Plan aux moindres carrés ; normale orientée vers la caméra (hauteur > 0 au-dessus)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centroid = points.mean(axis=0)
    normal = np.linalg.svd(points - centroid)[2][2]
    if np.dot(camera_center - centroid, normal) < 0:
        normal = -normal
    return Plane(point=centroid, normal=normal)


# ---------------------------------------------------------------------------
# Pose d'un objet rigide (dodécaèdre, plaque, planche...)
# ---------------------------------------------------------------------------

def model_from_board(board, scale=1000.0):
    """cv2.aruco.Board (coins en mètres) -> {id: coins (4, 3) en mm}."""
    return {int(i): np.asarray(c, np.float64).reshape(4, 3) * scale
            for i, c in zip(np.asarray(board.getIds()).ravel(), board.getObjPoints())}


def rigid_fit(model_pts, measured_pts, weights=None):
    """Kabsch (pondéré) : R, t tels que measured ~ R @ model + t. Retourne (R, t, rms mm)."""
    A = np.asarray(model_pts, float).reshape(-1, 3)
    B = np.asarray(measured_pts, float).reshape(-1, 3)
    w = np.ones(len(A)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ca, cb = w @ A, w @ B
    U, _, Vt = np.linalg.svd(((A - ca) * w[:, None]).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1))))
    return R, t, rms


@dataclass
class ObjectPose:
    R: np.ndarray                 # repère objet -> repère gauche rectifié
    t: np.ndarray                 # mm
    rms_mm: float                 # écart modèle / mesure
    used_ids: list
    dropped: dict = field(default_factory=dict)    # id -> raison

    def to_rect(self, p_obj):
        return self.R @ np.asarray(p_obj, float) + self.t


def marker_normal(corners_obj):
    """Normale sortante d'un marqueur (ordre ArUco HG, HD, BD, BG) : droite x haut."""
    c = np.asarray(corners_obj)
    n = np.cross(c[1] - c[0], c[0] - c[3])
    return n / np.linalg.norm(n)


def estimate_object_pose(stereo_markers, model, camera_centers, max_rms_mm=1.0,
                         min_facing_cos=0.26):
    """
    Pose d'un objet à partir de ses marqueurs triangulés.

    1. ajustement sur tous les marqueurs vus ;
    2. on écarte les faces vues trop de biais par l'une des deux caméras (coins mal
       localisés), comme MIN_FACING_COS du suivi mono-caméra ;
    3. on retire un par un les marqueurs dont l'écart au modèle dépasse max_rms_mm
       (autocollant mal collé, mauvaise détection).
    camera_centers : centres des caméras dans le repère rectifié (gauche, droite).
    """
    ids = [i for i in model if i in stereo_markers]
    if not ids:
        return None
    dropped = {}

    def fit(sel):
        return rigid_fit(np.vstack([model[i] for i in sel]),
                         np.vstack([stereo_markers[i].corners_3d for i in sel]))

    R, t, rms = fit(ids)
    if len(ids) > 1:
        cos = {}
        for i in ids:
            n = R @ marker_normal(model[i])
            c = R @ model[i].mean(axis=0) + t
            cos[i] = min(float(n @ (cc - c) / np.linalg.norm(cc - c)) for cc in camera_centers)
        good = [i for i in ids if cos[i] > min_facing_cos]
        if 0 < len(good) < len(ids):
            for i in set(ids) - set(good):
                dropped[i] = f"face vue de biais (cos {cos[i]:.2f})"
            ids = good
            R, t, rms = fit(ids)
    while True:
        # écart de CHAQUE marqueur au modèle : un autocollant décalé est repéré même au milieu
        # de 10 bons marqueurs (l'écart moyen, lui, resterait faible)
        res = [float(np.sqrt(np.mean(np.sum((model[i] @ R.T + t - stereo_markers[i].corners_3d) ** 2,
                                            axis=1)))) for i in ids]
        k = int(np.argmax(res))
        if res[k] <= max_rms_mm:
            return ObjectPose(R, t, rms, ids, dropped)
        if len(ids) == 1:
            dropped[ids[0]] = f"ecart au modele {res[0]:.2f} mm"
            return None
        dropped[ids[k]] = f"ecart au modele {res[k]:.2f} mm (autocollant mal colle ?)"
        ids = ids[:k] + ids[k + 1:]
        R, t, rms = fit(ids)


def pose_covariance(rig, pose, model, sigma_px):
    """
    Covariance (mm², repère gauche rectifié) de la position de l'objet : celle d'un point
    triangulé à sa distance, divisée par le nombre de marqueurs utilisés (chaque marqueur
    apporte une mesure quasi indépendante), plus l'écart au modèle.
    """
    C = rig.point_covariance(pose.t, sigma_px) / max(len(pose.used_ids), 1)
    return C + (pose.rms_mm ** 2) * np.eye(3)


# ---------------------------------------------------------------------------
# ChArUco (calibration)
# ---------------------------------------------------------------------------

def make_charuco_detector(board):
    """Détecteur ChArUco (OpenCV >= 4.7)."""
    return cv2.aruco.CharucoDetector(board)


def detect_charuco(detector, image):
    """Coins ChArUco : (ids (N,), coins (N, 2)) ou (None, None)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return None, None
    return (np.asarray(ids, np.int32).ravel(),
            np.asarray(corners, np.float64).reshape(-1, 2))


def charuco_object_points(board, ids):
    """Coordonnées (mm) des coins ChArUco d'ids donnés, dans le repère de la planche."""
    return np.asarray(board.getChessboardCorners(), np.float64)[np.asarray(ids)] * 1000.0


def common_charuco(ids_l, pts_l, ids_r, pts_r):
    """Coins vus par les deux caméras, dans le même ordre."""
    common = np.intersect1d(ids_l, ids_r)
    il = {int(i): k for k, i in enumerate(ids_l)}
    ir = {int(i): k for k, i in enumerate(ids_r)}
    return (common, pts_l[[il[int(i)] for i in common]], pts_r[[ir[int(i)] for i in common]])


def charuco_square_mm(board, ids, X):
    """Côté moyen des cases mesuré en 3D (coins voisins vus), pour le contrôle d'échelle."""
    nx = board.getChessboardSize()[0] - 1                    # coins par ligne
    pos = {int(i): k for k, i in enumerate(ids)}
    d = []
    for i, k in pos.items():
        for j in (i + 1, i + nx):                            # voisin à droite, en dessous
            if j in pos and (j != i + 1 or (i + 1) % nx != 0):
                d.append(np.linalg.norm(X[pos[j]] - X[k]))
    return float(np.mean(d)) if d else float("nan")
