"""
Suivi STÉRÉO de la sonde, de l'aiguille et du fantôme (SFALR).

Même programme que poc_tracking_aruco.py (mêmes fenêtres, touches, calibrations P / A /
1-2 / 3-4, enregistrement R, fichiers CSV compatibles avec lissage_trajectoire.py), mais
chaque pose est mesurée avec DEUX caméras :

  - marqueurs vus par les deux caméras : coins triangulés, puis ajustement 3D sur le modèle
    du dodécaèdre / de la plaque -> profondeur précise (≈ 0,3 mm par pixel à 25 cm, contre
    plusieurs mm en mono-caméra dans l'axe de la caméra) ;
  - objet vu par UNE seule caméra (main devant l'autre) : secours mono-caméra (solvePnP du
    code d'origine), avec la fiabilité correspondante pour le filtre de Kalman ;
  - hauteur / profondeur de la pointe mesurée par rapport au plan de la plaque fantôme
    (SKIN_REFERENCE = "plaque", par défaut), ou à une planche « peau » / une surface palpée.

    python suivi_stereo.py [--params stereo_params.npz]

Prérequis : calibration stéréo (capture_charuco.py -> calibration_stereo.py ->
controle_calibration.py). Les calibrations pivot / axe / sonde / surface sont celles du
programme d'origine (fichiers .npz à côté du script) : les refaire avec ce programme.
"""

import argparse
import os
import time

import cv2
import numpy as np

import poc_tracking_aruco as trk
import reglages as R
from stereo_core import (StereoRig, estimate_object_pose, fit_plane, markers_to_dict,
                         model_from_board, pose_covariance)

MAX_RMS_TOOL_MM = 1.0          # écart modèle / mesure toléré (dodécaèdres)
MAX_RMS_PLATE_MM = 1.5         # (plaque fantôme)
MIN_FACING_COS = trk.MIN_FACING_COS
# Fiabilité des mesures donnée au filtre de Kalman. Trop optimiste, le filtre prend le
# tremblement normal pour des « sauts », ignore les mesures puis se réinitialise brutalement
# (position instable). Valeurs réalistes pour deux webcams non synchronisées :
STEREO_PX_NOISE = 1.0          # bruit sur un coin (px) ~ erreur de calibration observée
STEREO_MIN_SIGMA_MM = 0.4      # écart-type minimal d'une position stéréo
# Secours mono-caméra : seulement si la stéréo manque depuis plus de MONO_AFTER_S (sinon le
# filtre prolonge sa prédiction), et avec une profondeur jugée moins fiable.
MONO_AFTER_S = 0.3
MONO_COV_FACTOR = 4.0          # covariance mono multipliée par ce facteur
# Surface de référence pour la HAUTEUR / PROFONDEUR de la pointe :
#   "plaque"  : le plan de la plaque fantôme (ids 20-31), décalé de PLATE_TO_SKIN_MM ;
#   "planche" : la planche peau ids 11-19 posée sur le fantôme (mesurée en direct) ;
#   "palpage" : surface touchée avec la pointe (touches 3 / 4 du programme d'origine).
SKIN_REFERENCE = "plaque"
PLATE_TO_SKIN_MM = 0.0         # hauteur de la surface de référence au-dessus de la plaque
SKIN_MIN_MARKERS = 2           # marqueurs de la planche peau nécessaires
SKIN_AVG_MAX = 150             # moyenne glissante du plan de peau (images)
SKIN_MOVE_MM, SKIN_MOVE_DEG = 1.0, 1.0   # écart qui signale un vrai déplacement du fantôme
SKIN_MOVE_FRAMES = 10


# ---------------------------------------------------------------------------
# Source d'images : deux caméras
# ---------------------------------------------------------------------------

class StereoSource:
    """Deux caméras lues en continu dans des fils séparés. Chaque image de la caméra gauche
    est associée à la dernière image de la droite ; l'écart de temps est mesuré (pas de rejet :
    les mouvements sont lents, et le contrôle épipolaire écarte les paires trop décalées)."""

    def __init__(self):
        caps = R.open_pair()
        self.sizes = []
        for cap in caps:
            ok, f = cap.read()
            self.sizes.append((f.shape[1], f.shape[0]) if ok else (0, 0))
        self.grab = [trk.FrameGrabber(c) for c in caps]
        self.last_n, self.dt_ms = 0, 0.0

    def read(self):
        left, t_left, self.last_n = self.grab[0].read(self.last_n)
        if left is None:
            return None, 0.0
        g = self.grab[1]
        t0 = time.perf_counter()
        while g.frame is None and time.perf_counter() - t0 < 2.0:
            time.sleep(0.001)
        with g.lock:
            right, t_right = g.frame, g.t
        if right is None:
            return None, 0.0
        self.dt_ms = 0.9 * self.dt_ms + 0.1 * abs(t_left - t_right) * 1000
        return (left, right), t_left

    def caps(self):
        """Caméras ouvertes : utilisé par les touches + / - (exposition) de run_tracking."""
        return [g.cap for g in self.grab]

    def process(self, tracker, frame, t_cap):
        return tracker.process_pair(frame[0], frame[1], t_cap)

    def view(self, frame, out):
        return draw_stereo_view(frame[0], frame[1], out)

    def info(self):
        return f" | ecart G/D {self.dt_ms:3.0f} ms"

    def close(self):
        for g in self.grab:
            g.stop()


def draw_stereo_view(left, right, out):
    """Image gauche (repère des poses) + vignette de l'image droite en bas à droite.
    Contours : vert = triangulé, orange = vu par une seule caméra, rouge = rejeté."""
    st = out.get("stereo", {})
    vis = left.copy()
    small = right.copy()
    for img, markers in ((vis, st.get("ml", {})), (small, st.get("mr", {}))):
        for i, c in markers.items():
            why = st.get("rejected", {}).get(i, "")
            col = (0, 255, 0) if i in st.get("sm", {}) else \
                (0, 165, 255) if why.startswith("vu seulement") else (0, 0, 255)
            cv2.polylines(img, [c.astype(np.int32)], True, col, 2)
    h = vis.shape[0] // 3
    small = cv2.resize(small, (int(h * small.shape[1] / small.shape[0]), h))
    vis[-h:, -small.shape[1]:] = small
    cv2.rectangle(vis, (vis.shape[1] - small.shape[1], vis.shape[0] - h),
                  (vis.shape[1] - 1, vis.shape[0] - 1), (255, 255, 255), 2)
    return vis


# ---------------------------------------------------------------------------
# Plan de la peau (planche ids 11-19)
# ---------------------------------------------------------------------------

class SkinPlane:
    """Plan de la peau dans le repère PLAQUE (convention du suivi : n.p + d = 0, n vers
    l'extérieur du fantôme, mètres), moyenné tant que le fantôme ne bouge pas."""

    def __init__(self):
        self.n_sum, self.c_sum, self.count, self.bad = None, None, 0, 0

    def update(self, pts_ph):
        """pts_ph : coins de la planche (N, 3) en mètres, repère plaque."""
        fit = fit_plane(pts_ph, camera_center=pts_ph.mean(axis=0) + np.array([0, 0, -1.0]))
        n, c = fit.normal, fit.point                       # n vers -z plaque = vers l'extérieur
        c = c - n * R.SKIN_THICKNESS_MM / 1000             # surface sous la planche
        if self.count:
            n0, c0 = self.normal, self.point
            moved = abs((c - c0) @ n0) * 1000 > SKIN_MOVE_MM or \
                np.degrees(np.arccos(np.clip(n @ n0, -1, 1))) > SKIN_MOVE_DEG
            if moved:
                self.bad += 1
                if self.bad < SKIN_MOVE_FRAMES:
                    return self.plane
                self.count = 0                             # le fantôme a vraiment bougé
            else:
                self.bad = 0
        if self.count == 0:
            self.n_sum, self.c_sum = np.zeros(3), np.zeros(3)
        if self.count >= SKIN_AVG_MAX:                     # moyenne glissante bornée
            self.n_sum *= (SKIN_AVG_MAX - 1) / SKIN_AVG_MAX
            self.c_sum *= (SKIN_AVG_MAX - 1) / SKIN_AVG_MAX
            self.count = SKIN_AVG_MAX - 1
        self.n_sum += n
        self.c_sum += c
        self.count += 1
        return self.plane

    @property
    def normal(self):
        return self.n_sum / np.linalg.norm(self.n_sum)

    @property
    def point(self):
        return self.c_sum / self.count

    @property
    def plane(self):
        n = self.normal
        return np.r_[n, -n @ self.point]


# ---------------------------------------------------------------------------
# Suivi stéréo : la mesure change, le filtrage est celui du code d'origine
# ---------------------------------------------------------------------------

def set_plate_reference():
    """Surface de référence = plan de la plaque fantôme, relevé de PLATE_TO_SKIN_MM.
    Repère plaque : z vers la table ; surface z = -h ; normale vers l'extérieur (-z)."""
    trk.skin_plane = np.array([0.0, 0.0, -1.0, -PLATE_TO_SKIN_MM / 1000.0])
    trk.calib_state["peau"] = True


class StereoTracker(trk.Tracker):

    def __init__(self, rig, size_left):
        super().__init__(rig.K[0], rig.D[0], size_left)
        self.rig = rig
        self.models = {n: model_from_board(b) for n, b in self.boards.items()}
        self.skin_model = model_from_board(R.skin_board())
        self.T_LR = rig.right_to_left()
        self.T_LR[:3, 3] /= 1000.0                         # mètres, comme le suivi
        self.kind, self.cov_left = {}, {}
        self.prev_mono = {}
        self.last_stereo = {}
        self.skin = SkinPlane()
        if SKIN_REFERENCE == "plaque":
            set_plate_reference()

    # --- mesure -----------------------------------------------------------------
    def _stereo_pose(self, name, sm, centers):
        max_rms = MAX_RMS_PLATE_MM if name == "fantome" else MAX_RMS_TOOL_MM
        pose = estimate_object_pose(sm, self.models[name], centers, max_rms, MIN_FACING_COS)
        if pose is None:
            return None
        R1 = self.rig.R_rect[0]
        T = np.eye(4)
        T[:3, :3] = R1.T @ pose.R
        T[:3, 3] = R1.T @ pose.t / 1000.0
        z = float(pose.t[2])
        used = np.vstack([self.models[name][i] for i in pose.used_ids])
        self.quality[name] = (pose.rms_mm * self.rig.f / z, len(pose.used_ids),
                              float(np.linalg.norm(np.ptp(used, axis=0))) / 1000.0)
        C = pose_covariance(self.rig, pose, self.models[name], STEREO_PX_NOISE)
        C = C + STEREO_MIN_SIGMA_MM ** 2 * np.eye(3)
        self.cov_left[name] = R1.T @ C @ R1
        self.kind[name] = "stereo"
        return T, f"stereo {len(pose.used_ids)} marq., ecart {pose.rms_mm:.2f} mm"

    def _mono_pose(self, name, det):
        """Secours : solvePnP du code d'origine sur la caméra qui voit le plus de marqueurs."""
        board = self.boards[name]
        ids_obj = set(self.models[name])
        order = sorted((0, 1), key=lambda s: -sum(int(i) in ids_obj for i in
                                                    (np.asarray(det[s][1]).ravel() if det[s][1] is not None else [])))
        for side in order:
            corners, ids = det[side]
            res, msg = trk.estimate_pose(board, corners, ids, self.rig.K[side], self.rig.D[side],
                                         self.prev_mono.get((name, side)))
            self.prev_mono[(name, side)] = res[:2] if res else None
            if res:
                T = trk.to_T(res[0], res[1])
                if side == 1:
                    T = self.T_LR @ T
                self.quality[name] = res[2:5]
                self.kind[name] = ("mono", side)
                return T, f"mono {'G' if side == 0 else 'D'} ({msg})"
        return None, "non detecte"

    def process_pair(self, left, right, t):
        det = []
        for img in (left, right):
            corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            det.append((corners, ids))
        ml, mr = markers_to_dict(*det[0]), markers_to_dict(*det[1])
        rejected = {}
        sm = self.rig.triangulate_markers(ml, mr, rejected)
        centers = [np.zeros(3), np.array([self.rig.baseline, 0.0, 0.0])]

        T, status = {}, {}
        for name in self.boards:
            self.kind.pop(name, None)
            res = self._stereo_pose(name, sm, centers)
            if res is not None:
                self.last_stereo[name] = t
            elif t - self.last_stereo.get(name, -1e9) < MONO_AFTER_S:
                res = (None, "stereo perdue un instant : prediction du filtre")
            else:
                res = self._mono_pose(name, det)
            if res[0] is not None:
                T[name] = res[0]
            status[name] = res[1]
            self.prev[name] = None                      # pas de zones de recherche (ROI)
        out = self.filter_poses(T, status, t, True, det[0][0], det[0][1], [])

        # plan de la peau
        skin_ids = [i for i in self.skin_model if i in sm]
        if SKIN_REFERENCE == "planche" and len(skin_ids) >= SKIN_MIN_MARKERS and out["T_ph"] is not None:
            pts = self.rig.rect_to_left(np.vstack([sm[i].corners_3d for i in skin_ids])) / 1000.0
            T_inv = np.linalg.inv(out["T_ph"])
            trk.skin_plane = self.skin.update(pts @ T_inv[:3, :3].T + T_inv[:3, 3])
            trk.calib_state["peau"] = True
        out["stereo"] = dict(ml=ml, mr=mr, sm=sm, rejected=rejected, kind=dict(self.kind),
                             skin_markers=len(skin_ids))
        return out

    # --- fiabilité de chaque mesure pour le filtre de Kalman ------------------------
    def measurement_cov(self, name, T_cam_obj, R_ph_cam):
        kind = self.kind.get(name)
        if kind == "stereo":
            return trk.SMOOTH_MEAS_GAIN ** 2 * (R_ph_cam @ self.cov_left[name] @ R_ph_cam.T)
        if kind == ("mono", 1):                           # mesure faite dans le repère droit
            T_right = np.linalg.inv(self.T_LR) @ T_cam_obj
            return MONO_COV_FACTOR * trk.measurement_cov(T_right, self.quality[name], self.rig.K[1],
                                                         R_ph_cam @ self.T_LR[:3, :3])
        return MONO_COV_FACTOR * trk.measurement_cov(T_cam_obj, self.quality[name], self.rig.K[0], R_ph_cam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="stereo_params.npz")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    trk.OUTPUT_DIR = here
    params = np.load(args.params if os.path.isabs(args.params) else os.path.join(here, args.params))
    rig = StereoRig(params)
    trk.load_calibrations()
    source = StereoSource()
    # touches + / - de run_tracking : même exposition pour les deux caméras
    trk.CAM_EXPOSURE = R.EXPOSURE_LEFT
    trk.CAM_BACKEND = cv2.CAP_V4L2 if R._is_v4l2(source.caps()[0]) else cv2.CAP_DSHOW
    if R.EXPOSURE_LEFT is None or R.EXPOSURE_RIGHT is None:
        print("ATTENTION : exposition automatique (EXPOSURE_LEFT/RIGHT = None) : flou en mouvement"
              " et temps de pose différents entre les deux caméras.")
    elif R.EXPOSURE_LEFT != R.EXPOSURE_RIGHT:
        print("Note : les touches + / - mettront les deux caméras à la même exposition.")
    for side, key in ((0, "image_size_left"), (1, "image_size_right")):
        if tuple(int(v) for v in params[key]) != source.sizes[side]:
            print(f"ATTENTION : camera {'gauche' if side == 0 else 'droite'} en {source.sizes[side]}"
                  f" mais calibree en {tuple(params[key])} : refaire la calibration.")
    ref = {"plaque": f"plan de la plaque fantome (+{PLATE_TO_SKIN_MM:g} mm)",
           "planche": "planche peau ids 11-19", "palpage": "surface palpee (touches 3/4)"}[SKIN_REFERENCE]
    print(f"Stereo : baseline {rig.baseline:.1f} mm | hauteur mesuree par rapport au {ref}")
    trk.run_tracking(StereoTracker(rig, source.sizes[0]), source, rig.K[0], rig.D[0])


if __name__ == "__main__":
    main()
