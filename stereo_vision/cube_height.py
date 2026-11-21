"""
Profondeur d'enfoncement d'une aiguille (éventuellement inclinée) par
stéréovision, à partir du cube ArUco fixé sur l'aiguille.

Chaîne de traitement
--------------------
1. Détection ArUco sur les deux images, rectification des coins
   (stereo_params.npz), appariement par ID, triangulation (P1, P2).
2. Pose complète du cube : ajustement 3D-3D (Kabsch) des coins triangulés
   sur le modèle du cube (même géométrie que cube_board() de l'autre groupe).
3. Plan de la peau : damier de calibration posé à plat sur le fantôme
   (ou plaque ArUco 20-31 de l'autre groupe). 'p' l'enregistre dans
   phantom_plane.npz : on peut ensuite retirer le damier (caméras fixes !).
4. Axe de l'aiguille = axe -Z du cube (sort du centre de la face du dessous).
   Intersection axe / plan = point d'entrée. Longueur enfoncée =
   (distance centre du cube -> pointe) - (distance centre du cube -> peau).
5. La distance centre -> pointe est mesurée ('z', pointe posée sur la peau)
   ou saisie dans CENTER_TO_TIP_MM.

Utilisation
-----------
    python cube_height.py                          # caméras en direct
    python cube_height.py --images L.png R.png     # paire BRUTE sauvegardée

Touches : p = enregistrer / oublier le plan du fantôme (damier visible)
          z = tare : pointe de l'aiguille posée sur la peau
          c = sauvegarder la paire brute      q = quitter
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np

from aruco_stereo import (
    MedianFilter,
    Plane,
    cube_model,
    detect_chessboard,
    detect_markers,
    estimate_cube_pose,
    fit_plane,
    make_detector,
    needle_depth,
    needle_state,
    distortion_is_invertible,
    plane_from_markers,
    rectify_points,
    triangulate_chessboard,
    triangulate_markers,
)

# ---------------------------------------------------------------------------
# PARAMÈTRES
# ---------------------------------------------------------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# Cube de l'autre groupe : ids 0-4 = sonde, 5-9 = aiguille. None = auto.
CUBE_FIRST_ID = None
CUBE_EDGE = 30.0               # mm (mesurer au pied à coulisse)
CUBE_MARKER = 24.0             # mm, côté du carré NOIR
MAX_CUBE_RMS_MM = 1.0          # écart modèle/mesure toléré

# Distance centre du cube -> pointe le long de l'aiguille
# (= CUBE_EDGE/2 + longueur d'aiguille qui dépasse sous le cube).
# None : la mesurer avec la touche 'z' (pointe posée sur la peau).
CENTER_TO_TIP_MM = None

# Plan de la peau
CHESSBOARD = (7, 6)            # coins intérieurs (comme calibrate.py)
SQUARE_SIZE = 20.0             # mm (pour le contrôle d'échelle)
PHANTOM_ARUCO_IDS = list(range(20, 32))   # plaque de l'autre groupe (optionnelle)
PLANE_OFFSET_MM = 0.0          # épaisseur du damier : le plan est abaissé d'autant
PLANE_FILE = "phantom_plane.npz"
TIP_FILE = "needle_tip.npz"

# "points" : détection sur images brutes + rectification des coins (champ complet)
# "remap"  : rectification des images complètes (champ réduit à ~50 % avec alpha=0)
RECTIFY_MODE = "points"

MAX_EPIPOLAR_ERROR_PX = 3.0
MEDIAN_WINDOW = 5

INDEX_LEFT, INDEX_RIGHT = 1, 2
WIDTH, HEIGHT = 1920, 1080
# ---------------------------------------------------------------------------


def open_cameras():
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    caps = []
    for index in (INDEX_LEFT, INDEX_RIGHT):
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # l'autofocus invalide la calibration
        caps.append(cap)
    return caps


def read_pair(caps):
    # grab() sur les deux PUIS retrieve() : prises de vue au plus près dans le temps
    if not (caps[0].grab() and caps[1].grab()):
        return None, None
    return caps[0].retrieve()[1], caps[1].retrieve()[1]


class NeedleTracker:
    def __init__(self, params):
        self.p = {k: params[k] for k in params.files}
        self.P1, self.P2 = self.p["P1"], self.p["P2"]
        self.detect = make_detector(ARUCO_DICT)
        self.models = {first: cube_model(first, CUBE_EDGE, CUBE_MARKER) for first in (0, 5)}

        self.plane, self.plane_locked, self.plane_info = None, False, ""
        d = self._load(PLANE_FILE)
        if d is not None:
            self.plane = Plane(point=d["point"], normal=d["normal"])
            self.plane_locked, self.plane_info = True, f"charge depuis {PLANE_FILE}"

        self.center_to_tip = CENTER_TO_TIP_MM
        d = self._load(TIP_FILE)
        if self.center_to_tip is None and d is not None:
            self.center_to_tip = float(d["center_to_tip"])
            print(f"distance centre -> pointe chargee : {self.center_to_tip:.1f} mm")

        self.f_skin = MedianFilter(MEDIAN_WINDOW)
        self.f_height = MedianFilter(MEDIAN_WINDOW)

    # --- fichiers liés à UNE calibration ----------------------------------------
    def _load(self, path):
        """Charge un fichier enregistré, sauf s'il vient d'une autre calibration."""
        if not os.path.exists(path):
            return None
        d = np.load(path)
        if "P1" not in d.files or not (np.allclose(d["P1"], self.P1) and np.allclose(d["P2"], self.P2)):
            print(f"{path} ignore : il a ete fait avec une autre calibration -> le refaire")
            return None
        return d

    def _save(self, path, **values):
        np.savez(path, P1=self.P1, P2=self.P2, **values)

    # --- rectification ------------------------------------------------------
    def _valid(self, side, pts):
        K, D = (self.p["K_left"], self.p["dist_left"]) if side == 0 else \
               (self.p["K_right"], self.p["dist_right"])
        return bool(np.all(distortion_is_invertible(pts, K, D)))

    def _rect(self, side, pts):
        if side == 0:
            return rectify_points(pts, self.p["K_left"], self.p["dist_left"], self.p["R1"], self.P1)
        return rectify_points(pts, self.p["K_right"], self.p["dist_right"], self.p["R2"], self.P2)

    def project_left(self, X):
        """Points 3D (repère rectifié) -> pixels de l'image affichée à gauche."""
        X = np.asarray(X, float).reshape(-1, 3)
        if RECTIFY_MODE == "remap":
            x = (self.P1 @ np.hstack([X, np.ones((len(X), 1))]).T).T
            return x[:, :2] / x[:, 2:]
        Xc = X @ self.p["R1"]               # = (R1^T X^T)^T : retour au repère caméra réel
        x, _ = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), self.p["K_left"], self.p["dist_left"])
        return x.reshape(-1, 2)

    def prepare(self, left, right):
        if RECTIFY_MODE == "remap":
            left = cv2.remap(left, self.p["map1x"], self.p["map1y"], cv2.INTER_LINEAR)
            right = cv2.remap(right, self.p["map2x"], self.p["map2y"], cv2.INTER_LINEAR)
        return left, right

    # --- traitement d'une paire -------------------------------------------------
    def process(self, left_raw, right_raw):
        left, right = self.prepare(left_raw, right_raw)
        ml, mr = detect_markers(self.detect, left), detect_markers(self.detect, right)
        if RECTIFY_MODE == "points":
            # marqueurs en bord d'image (modèle de distorsion faux) : écartés
            out_of_model = {i for i, c in ml.items() if not self._valid(0, c)} | \
                           {i for i, c in mr.items() if not self._valid(1, c)}
            ml_r = {i: self._rect(0, c) for i, c in ml.items() if i not in out_of_model}
            mr_r = {i: self._rect(1, c) for i, c in mr.items() if i not in out_of_model}
        else:
            ml_r, mr_r = ml, mr
        rejected = {}
        if RECTIFY_MODE == "points":
            for i in out_of_model:
                rejected[i] = "bord d'image (hors modele de distorsion)"
        for i in set(ml) - set(mr):
            rejected.setdefault(i, "vu seulement a GAUCHE")
        for i in set(mr) - set(ml):
            rejected.setdefault(i, "vu seulement a DROITE")
        sm = triangulate_markers(self.P1, self.P2, ml_r, mr_r, MAX_EPIPOLAR_ERROR_PX, rejected)
        out = dict(rejected=rejected, left=left, right=right, ml=ml, mr=mr, sm=sm, board=None,
                   board_plane=None, square_mm=None, plane_rms=None, pose=None,
                   state=None, inserted=None, vertical=None, first_id=None)

        # Plan de la peau (seulement s'il n'est pas déjà enregistré)
        if not self.plane_locked:
            plane = plane_from_markers(sm, PHANTOM_ARUCO_IDS, PLANE_OFFSET_MM)
            if plane is not None:
                out["board_plane"], self.plane_info = plane, "plaque ArUco"
            else:
                cl, cr = detect_chessboard(left, CHESSBOARD), detect_chessboard(right, CHESSBOARD)
                if cl is not None and cr is not None:
                    out["board"] = cl
                    if RECTIFY_MODE == "points":
                        if not (self._valid(0, cl) and self._valid(1, cr)):
                            cl = cr = None
                            self.plane_info = "damier trop au bord de l'image"
                        else:
                            cl, cr = self._rect(0, cl), self._rect(1, cr)
                if cl is not None and cr is not None:
                    X, epi = triangulate_chessboard(self.P1, self.P2, cl, cr, MAX_EPIPOLAR_ERROR_PX)
                    if X is not None:
                        plane = fit_plane(X)
                        out["plane_rms"] = float(np.sqrt(np.mean(
                            [plane.signed_distance(x) ** 2 for x in X])))
                        plane.point = plane.point - PLANE_OFFSET_MM * plane.normal
                        out["board_plane"], self.plane_info = plane, "damier"
                        grid = X.reshape(CHESSBOARD[1], CHESSBOARD[0], 3)
                        out["square_mm"] = float(np.mean(np.r_[
                            np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
                            np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()]))
            if out["board_plane"] is not None:
                self.plane = out["board_plane"]

        # Cube : choix automatique sonde (0-4) / aiguille (5-9)
        firsts = [CUBE_FIRST_ID] if CUBE_FIRST_ID is not None else (5, 0)
        counts = {f: sum(i in sm for i in self.models[f]) for f in firsts}
        first = max(counts, key=counts.get)
        if counts[first] > 0:
            out["first_id"] = first
            out["pose"] = estimate_cube_pose(sm, self.models[first], MAX_CUBE_RMS_MM)

        if out["pose"] is not None and self.plane is not None:
            st = needle_state(self.plane, out["pose"])
            if st is not None:
                st.center_to_skin_mm = self.f_skin.update(st.center_to_skin_mm)
                st.height_mm = self.f_height.update(st.height_mm)
                out["state"] = st
                if self.center_to_tip is not None:
                    out["inserted"], out["vertical"] = needle_depth(st, self.center_to_tip)
        return out

    # --- actions clavier --------------------------------------------------------
    def toggle_plane(self, out):
        if self.plane_locked:
            self.plane_locked, self.plane_info = False, "recherche"
            self.plane = None              # on oublie VRAIMENT l'ancien plan
            if os.path.exists(PLANE_FILE):
                os.remove(PLANE_FILE)
            print("plan oublie : reposer le damier sur le fantome")
        elif out is not None and out.get("board_plane") is None:
            print("damier non vu (ou rejete) sur cette image : plan NON enregistre")
        elif self.plane is not None:
            self._save(PLANE_FILE, point=self.plane.point, normal=self.plane.normal)
            self.plane_locked = True
            self.plane_info = "enregistre"
            print(f"plan enregistre dans {PLANE_FILE} : on peut retirer le damier")

    def tare(self, out):
        if out["state"] is None:
            print("tare impossible : cube ou plan non disponible")
            return
        self.center_to_tip = out["state"].center_to_skin_mm
        self._save(TIP_FILE, center_to_tip=self.center_to_tip)
        print(f"[tare] distance centre du cube -> pointe = {self.center_to_tip:.1f} mm "
              f"(aiguille sous le cube ~ {self.center_to_tip - CUBE_EDGE / 2:.1f} mm)")


def draw(out, tr):
    left, right = out["left"].copy(), out["right"].copy()
    for img, markers in ((left, out["ml"]), (right, out["mr"])):
        for mid, c in markers.items():
            col = (0, 255, 0) if mid in out["sm"] else (0, 0, 255)   # rouge = non apparié
            cv2.polylines(img, [c.astype(np.int32)], True, col, 3)
            cv2.putText(img, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
    if out["board"] is not None:
        cv2.drawChessboardCorners(left, CHESSBOARD, out["board"].astype(np.float32).reshape(-1, 1, 2), True)

    pose, st = out["pose"], out["state"]
    if pose is not None:
        axes = tr.project_left([pose.t] + [pose.to_cam(a) for a in np.eye(3) * 20])
        for k, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):   # x rouge, y vert, z bleu
            cv2.line(left, tuple(axes[0].astype(int)), tuple(axes[k + 1].astype(int)), col, 3)
    if st is not None:
        end = pose.t + st.direction * (tr.center_to_tip or st.center_to_skin_mm)
        a, b, e = tr.project_left([pose.t, end, st.entry_point]).astype(int)
        cv2.line(left, tuple(a), tuple(b), (255, 0, 255), 2)               # aiguille
        cv2.circle(left, tuple(e), 8, (0, 255, 255), -1)                  # point d'entrée

    L = []
    if tr.plane is None:
        L.append(("Plan peau : poser le damier a plat sur le fantome", (0, 0, 255)))
    else:
        txt = f"Plan peau : {tr.plane_info}" + (" (FIGE)" if tr.plane_locked else "  -> 'p' pour l'enregistrer")
        if out["square_mm"] is not None:
            txt += f" | case {out['square_mm']:.2f}/{SQUARE_SIZE:g} mm, planeite {out['plane_rms']:.2f} mm"
        L.append((txt, (255, 255, 0)))

    if pose is None:
        L.append(("Cube non trouve" + (f" (ids {out['first_id']}-{out['first_id'] + 4} vus mais rejetes)"
                                       if out["first_id"] is not None else ""), (0, 0, 255)))
    else:
        L.append((f"Cube ids {out['first_id']}-{out['first_id'] + 4} : faces {pose.used_ids}, "
                  f"ecart modele {pose.rms_mm:.2f} mm", (0, 255, 0)))
    if st is not None:
        L.append((f"Hauteur centre cube {st.height_mm:6.1f} mm | inclinaison {st.tilt_deg:4.1f} deg | "
                  f"centre->peau {st.center_to_skin_mm:6.1f} mm", (0, 255, 0)))
        if out["inserted"] is None:
            L.append(("Pointe posee sur la peau puis 'z'", (0, 200, 255)))
        else:
            L.append((f"ENFONCEE : {out['inserted']:5.1f} mm le long de l'aiguille | "
                      f"pointe a {out['vertical']:5.1f} mm sous la peau", (0, 255, 255)))
    for i, why in sorted(out["rejected"].items()):
        L.append((f"Marqueur {i} rejete : {why}", (0, 0, 255)))
    sides = " ".join(f"{i}:{m.measured_side_mm:.1f}" for i, m in out["sm"].items())
    L.append((f"Cotes marqueurs mesures (mm, attendu {CUBE_MARKER:g}) {sides}", (255, 255, 255)))

    for i, (txt, col) in enumerate(L):
        cv2.putText(left, txt, (20, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
        cv2.putText(left, txt, (20, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)

    h = 540
    return cv2.hconcat([cv2.resize(im, (int(h * im.shape[1] / im.shape[0]), h)) for im in (left, right)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="stereo_params.npz")
    parser.add_argument("--images", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="paire d'images BRUTES (non rectifiées)")
    parser.add_argument("--log", default="needle_log.csv")
    args = parser.parse_args()

    tr = NeedleTracker(np.load(args.params))

    if args.images:
        out = tr.process(cv2.imread(args.images[0]), cv2.imread(args.images[1]))
        print("detectes gauche :", sorted(out["ml"]), " droite :", sorted(out["mr"]))
        for mid, why in sorted(out["rejected"].items()):
            print(f"marqueur {mid} REJETE : {why}")
        for mid, m in out["sm"].items():
            print(f"marqueur {mid}: cote {m.measured_side_mm:.2f} mm, "
                  f"err. epipolaire {m.epipolar_error_px:.2f} px, centre {np.round(m.center, 1)}")
        if out["pose"] is not None:
            print("cube : faces", out["pose"].used_ids, "ecart modele %.2f mm" % out["pose"].rms_mm)
        if out["state"] is not None:
            st = out["state"]
            print(f"hauteur {st.height_mm:.1f} mm, inclinaison {st.tilt_deg:.1f} deg, "
                  f"centre->peau {st.center_to_skin_mm:.1f} mm, enfoncee {out['inserted']}")
        cv2.imshow("aiguille", draw(out, tr))
        cv2.waitKey(0)
        return

    caps = open_cameras()
    os.makedirs("captures", exist_ok=True)
    with open(args.log, "w", newline="") as log:
        writer = csv.writer(log)
        last_print = 0.0
        writer.writerow(["t", "height_mm", "tilt_deg", "center_to_skin_mm",
                         "inserted_mm", "vertical_mm", "faces"])
        while True:
            left, right = read_pair(caps)
            if left is None:
                print("Erreur de lecture camera")
                break
            out = tr.process(left, right)
            st = out["state"]
            writer.writerow([f"{time.time():.3f}",
                             *(["", "", ""] if st is None else
                               [f"{st.height_mm:.2f}", f"{st.tilt_deg:.2f}", f"{st.center_to_skin_mm:.2f}"]),
                             "" if out["inserted"] is None else f"{out['inserted']:.2f}",
                             "" if out["vertical"] is None else f"{out['vertical']:.2f}",
                             "" if out["pose"] is None else "-".join(map(str, out["pose"].used_ids))])

            if out["rejected"] and time.time() - last_print > 1.0:
                print("rejets :", out["rejected"])
                last_print = time.time()
            cv2.imshow("aiguille", draw(out, tr))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                tr.toggle_plane(out)
            elif key == ord("z"):
                tr.tare(out)
            elif key == ord("c"):
                stamp = time.strftime("%H%M%S")
                cv2.imwrite(f"captures/{stamp}_left.png", left)
                cv2.imwrite(f"captures/{stamp}_right.png", right)
                print("paire sauvegardee :", stamp)

    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
