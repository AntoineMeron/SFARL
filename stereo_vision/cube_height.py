"""
Hauteur d'un cube ArUco au-dessus d'un plan de référence (damier) par
stéréovision ; et, plus tard, profondeur d'une aiguille fixée sous le cube.

Chaîne de traitement
--------------------
1. Détection ArUco sur les deux images BRUTES, rectification des coins
   (stereo_params.npz), appariement par ID, triangulation (P1, P2).
2. Pose complète du cube : ajustement 3D-3D (Kabsch) des coins triangulés sur
   le modèle du cube (géométrie de cube_board() de l'autre groupe).
3. Plan de référence : damier posé à plat. 'p' le mesure (moyenne sur
   PLANE_FRAMES images) et l'enregistre dans reference_plane.npz : on peut
   ensuite poser le cube dessus (caméras fixes !).
4. Hauteurs au-dessus du plan : point le plus BAS du cube (0 s'il est posé,
   = épaisseur d'une cale), centre du cube, point le plus haut.
5. Aiguille (optionnel) : axe = -Z du cube ; 'z' avec la pointe posée sur le
   plan mesure la distance centre -> pointe ; ensuite longueur enfoncée.

Utilisation
-----------
    python cube_height.py                          # caméras en direct
    python cube_height.py --images L.png R.png     # paire BRUTE sauvegardée

Touches : p = mesurer le plan (damier visible, rien posé dessus)
          m = mesure moyennée de la hauteur du cube -> mesures_hauteur.csv
          z = tare aiguille (pointe posée sur le plan)
          c = sauvegarder la paire brute dans captures/      q = quitter
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np

from camera_settings import CHECKERBOARD, SQUARE_SIZE
from aruco_stereo import (
    MedianFilter,
    Plane,
    chessboard_square_mm,
    cube_heights,
    cube_model,
    detect_chessboard,
    detect_markers,
    distortion_is_invertible,
    estimate_cube_pose,
    fit_plane,
    make_detector,
    needle_depth,
    needle_state,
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
CUBE_MARKER = 24.0             # mm, côté du carré NOIR d'un marqueur
MAX_CUBE_RMS_MM = 1.0          # écart modèle/mesure toléré (marqueur mal collé -> écarté)

# Plan de référence : damier de calibration (dimensions dans camera_settings.py)
CHESSBOARD = CHECKERBOARD
PLANE_OFFSET_MM = 0.0          # épaisseur du support du damier si on veut la surface dessous
PLANE_FRAMES = 15              # images moyennées pour le plan
PLANE_FILE = "reference_plane.npz"

MEASURE_FRAMES = 30            # images moyennées pour une mesure 'm'
MEASURE_FILE = "mesures_hauteur.csv"
TIMEOUT_FRAMES = 150           # abandon d'une mesure si l'objet n'est pas vu (~5 s)

# Aiguille (optionnel) : distance centre du cube -> pointe le long de l'axe -Z
# (= CUBE_EDGE/2 + longueur qui dépasse). None : la mesurer avec 'z'.
CENTER_TO_TIP_MM = None
TIP_FILE = "needle_tip.npz"

MAX_EPIPOLAR_ERROR_PX = 5.0    # écart vertical G/D toléré après rectification
MEDIAN_WINDOW = 5              # lissage de l'affichage (les mesures 'm' sont brutes)
LOG_FILE = "cube_log.csv"      # toutes les images, pour analyse

# ---------------------------------------------------------------------------


class Averager:
    """Accumule des valeurs sur n images (abandon après timeout images)."""

    def __init__(self, n, timeout=None):
        self.n, self.values = n, []
        self.timeout = TIMEOUT_FRAMES if timeout is None else timeout

    def add(self, value):
        self.timeout -= 1
        if value is not None:
            self.values.append(value)

    @property
    def done(self):
        return len(self.values) >= self.n

    @property
    def failed(self):
        return self.timeout <= 0 and not self.done


class CubeTracker:
    def __init__(self, params):
        self.p = {k: params[k] for k in params.files}
        self.P1, self.P2 = self.p["P1"], self.p["P2"]
        self.detect = make_detector(ARUCO_DICT)
        self.models = {first: cube_model(first, CUBE_EDGE, CUBE_MARKER) for first in (0, 5)}

        self.plane, self.plane_info = None, "pas de plan : poser le damier, puis 'p'"
        d = self._load(PLANE_FILE)
        if d is not None:
            self.plane = Plane(point=d["point"], normal=d["normal"])
            self.plane_info = f"charge ({PLANE_FILE})"

        self.center_to_tip = CENTER_TO_TIP_MM
        d = self._load(TIP_FILE)
        if self.center_to_tip is None and d is not None:
            self.center_to_tip = float(d["center_to_tip"])
            print(f"aiguille : distance centre -> pointe chargee = {self.center_to_tip:.1f} mm")

        self.plane_capture = self.measure_capture = self.tare_capture = None
        self.board_msg, self.info_before_capture = "", self.plane_info
        self.n_measures = 0
        self.filters = {k: MedianFilter(MEDIAN_WINDOW) for k in ("bottom", "center", "top", "skin")}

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
        """Coins détectés sur l'image BRUTE -> coordonnées rectifiées (champ complet,
        pas d'interpolation de l'image : plus précis et plus rapide que cv2.remap)."""
        if side == 0:
            return rectify_points(pts, self.p["K_left"], self.p["dist_left"], self.p["R1"], self.P1)
        return rectify_points(pts, self.p["K_right"], self.p["dist_right"], self.p["R2"], self.P2)

    def project_left(self, X):
        """Points 3D (repère rectifié) -> pixels de l'image affichée à gauche."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.p["R1"]               # = (R1^T X^T)^T : retour au repère caméra réel
        x, _ = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), self.p["K_left"], self.p["dist_left"])
        return x.reshape(-1, 2)

    # --- damier -------------------------------------------------------------------
    def measure_board(self, left, right):
        """Retourne (coins gauche bruts, points 3D, message)."""
        cl, cr = detect_chessboard(left, CHESSBOARD), detect_chessboard(right, CHESSBOARD)
        if cl is None or cr is None:
            where = "dans les deux images" if cl is None and cr is None else \
                    "a GAUCHE" if cl is None else "a DROITE"
            return None, None, f"damier non detecte {where}"
        if not (self._valid(0, cl) and self._valid(1, cr)):
            return cl, None, "damier trop au bord de l'image"
        X, epi = triangulate_chessboard(self.P1, self.P2, self._rect(0, cl), self._rect(1, cr),
                                        MAX_EPIPOLAR_ERROR_PX)
        if X is None:
            return cl, None, (f"damier REJETE : ecart vertical G/D {epi:.1f} px "
                              f"(max {MAX_EPIPOLAR_ERROR_PX:g}) -> refaire la calibration")
        return cl, X, f"damier vu (ecart vertical {epi:.1f} px)"

    # --- traitement d'une paire -------------------------------------------------
    def process(self, left, right):
        ml, mr = detect_markers(self.detect, left), detect_markers(self.detect, right)

        rejected = {}
        # marqueurs là où le modèle de distorsion est faux : écartés
        for side, markers in ((0, ml), (1, mr)):
            for i, c in markers.items():
                if not self._valid(side, c):
                    rejected[i] = "bord d'image (hors modele de distorsion)"
        for i in set(ml) - set(mr):
            rejected.setdefault(i, "vu seulement a GAUCHE")
        for i in set(mr) - set(ml):
            rejected.setdefault(i, "vu seulement a DROITE")
        ml_r = {i: self._rect(0, c) for i, c in ml.items() if i not in rejected}
        mr_r = {i: self._rect(1, c) for i, c in mr.items() if i not in rejected}
        sm = triangulate_markers(self.P1, self.P2, ml_r, mr_r, MAX_EPIPOLAR_ERROR_PX, rejected)

        out = dict(left=left, right=right, ml=ml, mr=mr, sm=sm, rejected=rejected,
                   board=None, square_mm=None, plane_rms=None, pose=None, first_id=None,
                   raw=None, heights=None, state=None, inserted=None, vertical=None)

        # Plan : on cherche le damier tant qu'il n'y a pas de plan, ou pendant 'p'
        if self.plane is None or self.plane_capture is not None:
            out["board"], X, msg = self.measure_board(left, right)
            self.board_msg = msg
            if X is not None:
                plane = fit_plane(X)
                out["square_mm"] = chessboard_square_mm(X, CHESSBOARD)
                out["plane_rms"] = float(np.sqrt(np.mean([plane.signed_distance(x) ** 2 for x in X])))
            if self.plane_capture is not None:
                self.plane_capture.add(X)
                self._finish_plane_capture()
            elif self.plane is None:
                self.plane_info = msg + ("  -> 'p' pour mesurer le plan" if X is not None else "")

        # Cube : choix automatique aiguille (5-9) / sonde (0-4)
        firsts = [CUBE_FIRST_ID] if CUBE_FIRST_ID is not None else (5, 0)
        counts = {f: sum(i in sm for i in self.models[f]) for f in firsts}
        first = max(counts, key=counts.get)
        if counts[first] > 0:
            out["first_id"] = first
            out["pose"] = estimate_cube_pose(sm, self.models[first], MAX_CUBE_RMS_MM)

        if out["pose"] is not None and self.plane is not None:
            raw = cube_heights(self.plane, out["pose"], CUBE_EDGE)
            st = needle_state(self.plane, out["pose"])
            if st is not None:
                raw["skin"] = st.center_to_skin_mm
                raw["tilt"] = st.tilt_deg
            out["raw"] = raw
            out["heights"] = {k: self.filters[k].update(v) for k, v in raw.items() if k in self.filters}
            if st is not None:
                st.center_to_skin_mm = out["heights"]["skin"]
                out["state"] = st
                if self.center_to_tip is not None:
                    out["inserted"], out["vertical"] = needle_depth(st, self.center_to_tip)
        else:
            for f in self.filters.values():
                f.reset()

        if self.measure_capture is not None:
            self.measure_capture.add(None if out["raw"] is None else
                                     dict(out["raw"], faces=len(out["pose"].used_ids),
                                          rms=out["pose"].rms_mm))
            self._finish_measure()
        if self.tare_capture is not None:
            self.tare_capture.add(None if out["raw"] is None else out["raw"].get("skin"))
            self._finish_tare()
        return out

    # --- mesures moyennées ----------------------------------------------------------
    def start_plane_capture(self):
        self.plane_capture = Averager(PLANE_FRAMES)
        self.info_before_capture = self.plane_info
        print(f"mesure du plan sur {PLANE_FRAMES} images : ne touchez a rien...")

    def _finish_plane_capture(self):
        cap = self.plane_capture
        if cap.failed:
            self.plane_capture = None
            self.plane_info = self.info_before_capture
            print(f"plan NON mesure : {self.board_msg}"
                  + (" (on garde l'ancien plan)" if self.plane is not None else ""))
            return
        if not cap.done:
            self.plane_info = f"mesure du plan : {len(cap.values)}/{cap.n} images"
            return
        X = np.vstack(cap.values)
        plane = fit_plane(X)
        rms = float(np.sqrt(np.mean([plane.signed_distance(x) ** 2 for x in X])))
        square = float(np.mean([chessboard_square_mm(x, CHESSBOARD) for x in cap.values]))
        dist = float(np.linalg.norm(X.mean(axis=0)))
        plane.point = plane.point - PLANE_OFFSET_MM * plane.normal
        self.plane, self.plane_capture = plane, None
        self._save(PLANE_FILE, point=plane.point, normal=plane.normal)
        self.plane_info = f"mesure : case {square:.2f}/{SQUARE_SIZE:g} mm, planeite {rms:.2f} mm, a {dist:.0f} mm"
        print(f"plan enregistre dans {PLANE_FILE} : case {square:.2f} mm (attendu {SQUARE_SIZE:g}), "
              f"planeite {rms:.2f} mm, distance {dist:.0f} mm. On peut poser le cube.")

    def start_measure(self):
        if self.plane is None:
            print("mesure impossible : mesurez d'abord le plan ('p')")
            return
        self.measure_capture = Averager(MEASURE_FRAMES)
        print(f"mesure de la hauteur sur {MEASURE_FRAMES} images : ne touchez a rien...")

    def _finish_measure(self):
        cap = self.measure_capture
        if cap.failed:
            self.measure_capture = None
            print("mesure abandonnee : cube pas assez vu")
            return
        if not cap.done:
            return
        self.measure_capture = None
        self.n_measures += 1
        res = {}
        for k in ("bottom", "center", "top"):
            v = np.array([x[k] for x in cap.values])
            res[k] = (float(v.mean()), float(v.std()))
        faces = float(np.mean([x["faces"] for x in cap.values]))
        rms = float(np.mean([x["rms"] for x in cap.values]))
        new_file = not os.path.exists(MEASURE_FILE)
        with open(MEASURE_FILE, "a", newline="") as f:
            w = csv.writer(f, delimiter=";")
            if new_file:
                w.writerow(["mesure", "heure", "bas_mm", "bas_ecart_type_mm", "centre_mm",
                            "centre_ecart_type_mm", "haut_mm", "haut_ecart_type_mm",
                            "faces_vues_moy", "ecart_modele_mm", "images"])
            w.writerow([self.n_measures, time.strftime("%H:%M:%S"),
                        *[f"{x:.3f}".replace(".", ",") for k in ("bottom", "center", "top") for x in res[k]],
                        f"{faces:.1f}".replace(".", ","), f"{rms:.3f}".replace(".", ","), len(cap.values)])
        print(f"MESURE {self.n_measures} : bas du cube {res['bottom'][0]:.2f} +/- {res['bottom'][1]:.2f} mm | "
              f"centre {res['center'][0]:.2f} +/- {res['center'][1]:.2f} mm | "
              f"haut {res['top'][0]:.2f} mm  ({len(cap.values)} images, {faces:.1f} faces) -> {MEASURE_FILE}")

    def start_tare(self):
        if self.plane is None:
            print("tare impossible : mesurez d'abord le plan ('p')")
            return
        self.tare_capture = Averager(PLANE_FRAMES)
        print("tare aiguille : pointe posee sur le plan, ne bougez pas...")

    def _finish_tare(self):
        cap = self.tare_capture
        if cap.failed:
            self.tare_capture = None
            print("tare abandonnee : cube non vu, ou axe -Z du cube pas dirige vers le plan")
            return
        if not cap.done:
            return
        self.tare_capture = None
        self.center_to_tip = float(np.mean(cap.values))
        self._save(TIP_FILE, center_to_tip=self.center_to_tip)
        print(f"[tare] distance centre du cube -> pointe = {self.center_to_tip:.1f} mm "
              f"(aiguille sous le cube ~ {self.center_to_tip - CUBE_EDGE / 2:.1f} mm)")


def draw(out, tr):
    left, right = out["left"].copy(), out["right"].copy()
    one_side = {i for i, why in out["rejected"].items() if why.startswith("vu seulement")}
    for img, markers in ((left, out["ml"]), (right, out["mr"])):
        for mid, c in markers.items():
            # vert = utilisé ; orange = vu par une seule caméra (normal) ; rouge = rejeté
            col = (0, 255, 0) if mid in out["sm"] else (0, 165, 255) if mid in one_side else (0, 0, 255)
            cv2.polylines(img, [c.astype(np.int32)], True, col, 3)
            cv2.putText(img, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
    if out["board"] is not None:
        cv2.drawChessboardCorners(left, CHESSBOARD, out["board"].astype(np.float32).reshape(-1, 1, 2), True)

    pose, st = out["pose"], out["state"]
    if pose is not None:
        axes = tr.project_left([pose.t] + [pose.to_cam(a) for a in np.eye(3) * 20])
        for k, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):   # x rouge, y vert, z bleu
            cv2.line(left, tuple(axes[0].astype(int)), tuple(axes[k + 1].astype(int)), col, 3)
    if st is not None and tr.center_to_tip is not None:
        end = pose.t + st.direction * tr.center_to_tip
        a, b, e = tr.project_left([pose.t, end, st.entry_point]).astype(int)
        cv2.line(left, tuple(a), tuple(b), (255, 0, 255), 2)               # aiguille
        cv2.circle(left, tuple(e), 8, (0, 255, 255), -1)                  # point d'entrée

    plane_col = (255, 255, 0) if tr.plane is not None else \
        (0, 165, 255) if tr.plane_info.startswith("damier vu") else (0, 0, 255)
    L = [(f"Plan : {tr.plane_info}", plane_col)]
    if out["square_mm"] is not None and tr.plane_capture is None:
        L.append((f"Damier : case {out['square_mm']:.2f}/{SQUARE_SIZE:g} mm, "
                  f"planeite {out['plane_rms']:.2f} mm", (255, 255, 0)))

    if pose is None and out["first_id"] is None:
        L.append(("Cube : aucun marqueur vu par les deux cameras", (180, 180, 180)))
    elif pose is None:
        L.append((f"Cube ids {out['first_id']}-{out['first_id'] + 4} vus mais REJETES "
                  "(ecart au modele trop grand : marqueur mal colle ?)", (0, 0, 255)))
    else:
        L.append((f"Cube ids {out['first_id']}-{out['first_id'] + 4} : faces {pose.used_ids}, "
                  f"ecart modele {pose.rms_mm:.2f} mm", (0, 255, 0)))
    h = out["heights"]
    if h is not None:
        L.append((f"HAUTEUR bas du cube {h['bottom']:6.1f} mm | centre {h['center']:6.1f} mm | "
                  f"haut {h['top']:6.1f} mm", (0, 255, 255)))
    if st is not None and tr.center_to_tip is not None:
        L.append((f"Aiguille : enfoncee {out['inserted']:5.1f} mm | pointe a {out['vertical']:5.1f} mm "
                  f"sous le plan | inclinaison {st.tilt_deg:4.1f} deg", (255, 0, 255)))
    if tr.measure_capture is not None:
        L.append((f"MESURE EN COURS : {len(tr.measure_capture.values)}/{tr.measure_capture.n} - "
                  "ne touchez a rien", (0, 165, 255)))
    if one_side:
        L.append((f"Faces vues par une seule camera (normal) : {sorted(one_side)}", (180, 180, 180)))
    for i, why in sorted(out["rejected"].items()):
        if i not in one_side:
            L.append((f"Marqueur {i} rejete : {why}", (0, 0, 255)))
    sides = " ".join(f"{i}:{m.measured_side_mm:.1f}" for i, m in out["sm"].items())
    if sides:
        L.append((f"Cotes marqueurs mesures (mm, attendu {CUBE_MARKER:g}) {sides}", (255, 255, 255)))

    h = 450   # 2 x 800 px de large : tient sur un écran 1600 px
    images = cv2.hconcat([cv2.resize(im, (int(h * im.shape[1] / im.shape[0]), h)) for im in (left, right)])
    panel = np.zeros((20 + 32 * len(L), images.shape[1], 3), np.uint8)      # bandeau d'informations
    for i, (txt, col) in enumerate(L):
        cv2.putText(panel, txt, (12, 30 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
    return cv2.vconcat([images, panel])


def print_report(out):
    print("detectes gauche :", sorted(out["ml"]), " droite :", sorted(out["mr"]))
    for mid, why in sorted(out["rejected"].items()):
        print(f"marqueur {mid} REJETE : {why}")
    for mid, m in out["sm"].items():
        print(f"marqueur {mid}: cote {m.measured_side_mm:.2f} mm, "
              f"ecart vertical {m.epipolar_error_px:.2f} px, centre {np.round(m.center, 1)}")
    if out["pose"] is not None:
        print("cube : faces", out["pose"].used_ids, "ecart modele %.2f mm" % out["pose"].rms_mm)
    if out["raw"] is not None:
        r = out["raw"]
        print(f"hauteur : bas {r['bottom']:.2f} mm, centre {r['center']:.2f} mm, haut {r['top']:.2f} mm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="stereo_params.npz")
    parser.add_argument("--images", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="paire d'images BRUTES (non rectifiées)")
    args = parser.parse_args()

    tr = CubeTracker(np.load(args.params))

    if args.images:
        left, right = cv2.imread(args.images[0]), cv2.imread(args.images[1])
        out = tr.process(left, right)
        if tr.plane is None:
            print("pas de plan :", tr.plane_info)
        print_report(out)
        cv2.imshow("cube", draw(out, tr))
        cv2.waitKey(0)
        return

    from camera_settings import open_pair, read_pair   # seulement en direct
    caps = open_pair()
    os.makedirs("captures", exist_ok=True)
    print(__doc__.split("Touches :")[1])
    with open(LOG_FILE, "w", newline="") as log:
        writer = csv.writer(log, delimiter=";")
        writer.writerow(["t", "bas_mm", "centre_mm", "haut_mm", "faces", "ecart_modele_mm",
                         "enfoncee_mm"])
        last_print = 0.0
        while True:
            left, right = read_pair(caps)
            if left is None:
                print("Erreur de lecture camera")
                break
            out = tr.process(left, right)
            r = out["raw"]
            writer.writerow([f"{time.time():.3f}",
                             *(["", "", ""] if r is None else
                               [f"{r[k]:.3f}".replace(".", ",") for k in ("bottom", "center", "top")]),
                             "" if out["pose"] is None else "-".join(map(str, out["pose"].used_ids)),
                             "" if out["pose"] is None else f"{out['pose'].rms_mm:.3f}".replace(".", ","),
                             "" if out["inserted"] is None else f"{out['inserted']:.3f}".replace(".", ",")])

            real = {i: w for i, w in out["rejected"].items() if not w.startswith("vu seulement")}
            if real and time.time() - last_print > 1.0:
                print("rejets :", real)
                last_print = time.time()
            cv2.imshow("cube", draw(out, tr))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                tr.start_plane_capture()
            elif key == ord("m"):
                tr.start_measure()
            elif key == ord("z"):
                tr.start_tare()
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
