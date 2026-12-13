"""
Suivi stéréo SIMPLE : plaque fantôme + dodécaèdre de l'aiguille -> hauteur de la pointe.

Pas de filtre de Kalman, pas de secours mono-caméra, pas de stabilisateur : ce qui est
affiché est la mesure BRUTE de chaque paire d'images. Le but est de voir tout de suite
quelle étape ne marche pas. Cinq lignes, à lire dans l'ordre (vert = OK, orange = limite,
rouge = bloquant) :

  1 CAMERAS     marqueurs vus à gauche / à droite / par les deux.
                Test : main devant la caméra physiquement à GAUCHE -> l'image de GAUCHE
                (à gauche dans la fenêtre) doit devenir noire.
  2 CALIBRATION écart vertical G/D des marqueurs vus par les deux caméras.
                < 2 px : bon ; 2-8 px : limite ; > 8 px (MAX_EPIPOLAR_PX) : marqueurs rejetés.
  3 PLAQUE      pose stéréo de la plaque, et taille mesurée d'un marqueur (vrai : 30 mm).
  4 AIGUILLE    pose stéréo du dodécaèdre (nombre de marqueurs, écart au modèle).
  5 POINTE      hauteur de la pointe au-dessus du plan de la plaque (pivot.npz requis).

Couleurs des contours : vert = utilisé en stéréo ; jaune = triangulé mais écarté (écart
au modèle) ; orange = vu par une seule caméra ; rouge = rejeté (raison dans la ligne).

Touches : M = mesure de 5 s (moyenne ± écart-type de la hauteur)
          P = pivot STÉRÉO (pointe dans un petit creux fixe, incliner l'aiguille dans tous
              les sens pendant ~20 s, puis P) -> pivot.npz
          R = démarrer / arrêter l'enregistrement CSV      Q = quitter
          S = capture pour le rapport : images brutes gauche et droite + vue annotée
              (dossier captures/)

    python stereo_simple.py [--params stereo_params.npz]

Utilise : reglages.py (caméras), stereo_params.npz (calibration), stereo_core.py
(triangulation, ajustement), et seulement les DÉFINITIONS de poc_tracking_aruco.py
(géométrie du dodécaèdre et de la plaque, geometrie_aiguille.npz s'il existe).
"""

import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

import poc_tracking_aruco as trk
import reglages as R
from stereo_core import StereoRig, estimate_object_pose, markers_to_dict, model_from_board

PLATE_TO_SKIN_MM = 0.0     # hauteur de la surface du fantôme au-dessus de la plaque (mm)
MAX_RMS_MM = {"plaque": 1.5, "aiguille": 1.0}    # écart modèle / mesure toléré par marqueur
MIN_FACING_COS = 0.26      # face vue à plus de ~75° de biais : écartée
MAX_EPIPOLAR_PX = 8.0      # écart vertical G/D toléré par marqueur (5 px était trop strict ;
                           # l'écart vertical n'entre pas dans la profondeur)
MEASURE_S = 5.0            # durée de la mesure M
PIVOT_MIN_POSES = 40       # pivot : poses stéréo (aiguille >= 2 marqueurs) nécessaires
PIVOT_MIN_DEG = 20.0       # pivot : inclinaison balayée minimale
PIVOT_MAX_RMS_MM = 1.5     # pivot : résidu maximal accepté
VIEW_W = 1400              # largeur de l'image affichée (les deux images côte à côte)
WINDOW_W = 1100            # largeur de la fenêtre à l'ouverture (redimensionnable à la souris)

GREEN, ORANGE, RED, YELLOW, WHITE = (0, 200, 0), (0, 165, 255), (0, 0, 255), (0, 220, 220), (255, 255, 255)


def side_mm(c):
    c = np.asarray(c, float)
    return float(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).mean())


def load_tip_mm(folder):
    """Pointe de l'aiguille dans le repère du dodécaèdre (mm), depuis pivot.npz."""
    path = os.path.join(folder, "pivot.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    if "forme" in d.files and str(d["forme"]) != trk.TOOL_SHAPE:
        return None
    return np.asarray(d["tip"], float) * 1000.0


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def pivot_solve(rel):
    """rel : liste de (R, p) = pose de l'aiguille dans le repère plaque (mm).
    Pointe fixe : R_i tip + p_i = q  ->  [R_i  -I][tip; q] = -p_i (moindres carrés), puis un
    second passage sans les poses aberrantes (> 3 x la médiane). Renvoie (tip, q, rms, n, balayage)."""
    def solve(sel):
        A = np.vstack([np.hstack([R, -np.eye(3)]) for R, _ in sel])
        b = np.hstack([-p for _, p in sel])
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        res = np.linalg.norm((A @ x - b).reshape(-1, 3), axis=1)
        return x[:3], x[3:], res
    tip, q, res = solve(rel)
    keep = [r for r, e in zip(rel, res) if e <= max(3 * np.median(res), 1.0)]
    if len(keep) >= 10:
        tip, q, res = solve(keep)
        rel = keep
    spread = max(rot_deg(rel[0][0], R) for R, _ in rel)
    return tip, q, float(np.sqrt(np.mean(res ** 2))), len(rel), spread


def make_models():
    return {"plaque": model_from_board(trk.phantom_board()),
            "aiguille": model_from_board(trk.tool_board(trk.NEEDLE_IDS_START))}


def mesurer(rig, models, detector, left, right, tip_mm=None, plate_before=None):
    """Mesure brute d'une paire. Renvoie un dict avec tout ce qui est affiché."""
    det = [detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[:2] for img in (left, right)]
    ml, mr = markers_to_dict(*det[0]), markers_to_dict(*det[1])
    ours = {i for m in models.values() for i in m}
    ml = {i: c for i, c in ml.items() if i in ours}
    mr = {i: c for i, c in mr.items() if i in ours}
    rejected = {}
    sm = rig.triangulate_markers(ml, mr, rejected)

    dy, neg = [], 0
    for i in set(ml) & set(mr):
        if rig.valid(0, ml[i]) and rig.valid(1, mr[i]):
            cl, cr = rig.rect(0, ml[i]), rig.rect(1, mr[i])
            dy.append(float(np.mean(cl[:, 1] - cr[:, 1])))
            neg += int(np.mean(cl[:, 0] - cr[:, 0]) <= 0)

    centers = [np.zeros(3), np.array([rig.baseline, 0.0, 0.0])]
    out = dict(ml=ml, mr=mr, sm=sm, rejected=rejected, dy=dy, neg=neg, poses={}, why={}, used=set(),
               dropped=set())
    for name, model in models.items():
        pose = estimate_object_pose(sm, model, centers, MAX_RMS_MM[name], MIN_FACING_COS) \
            if any(i in sm for i in model) else None
        out["poses"][name] = pose
        if pose is not None:
            out["used"] |= set(pose.used_ids)
            out["dropped"] |= set(pose.dropped)
        else:
            why = Counter(f"ecart vertical > {rig.max_epi:g} px" if rejected[i].startswith("ecart vertical")
                          else rejected[i].split(" (")[0] for i in model if i in rejected)
            if any(i in sm for i in model):
                why[f"ecart au modele > {MAX_RMS_MM[name]:g} mm"] += 1
            out["why"][name] = ", ".join(f"{v} {k}" for k, v in why.most_common()) or "aucun marqueur vu"
    sides = [sm[i].measured_side_mm for i in models["plaque"] if i in sm]
    out["plate_side"] = float(np.median(sides)) if sides else None
    out["plate_side_true"] = side_mm(next(iter(models["plaque"].values())))

    plate = out["poses"]["plaque"] or plate_before
    out["plate_used"] = plate
    needle = out["poses"]["aiguille"]
    if plate is not None and needle is not None and tip_mm is not None:
        tip = needle.R @ tip_mm + needle.t                  # repère gauche rectifié (mm)
        p = plate.R.T @ (tip - plate.t)                     # repère plaque
        cam = plate.R.T @ (-plate.t)                        # caméra gauche dans le repère plaque
        out["pointe_plaque"] = p
    if plate is not None and needle is not None:
        out["rel"] = (plate.R.T @ needle.R, plate.R.T @ (needle.t - plate.t))
        out["hauteur"] = float(p[2] * np.sign(cam[2]))      # > 0 : du côté des caméras
    return out


def _poly(img, c, color, label=None):
    cv2.polylines(img, [np.asarray(c, np.int32)], True, color, 3)
    if label is not None:
        x, y = np.asarray(c).min(axis=0)
        cv2.putText(img, str(label), (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def draw(left, right, m, lines):
    views = []
    for img, markers in ((left.copy(), m["ml"]), (right.copy(), m["mr"])):
        for i, c in markers.items():
            col = GREEN if i in m["used"] else YELLOW if i in m["dropped"] or i in m["sm"] else \
                ORANGE if m["rejected"].get(i, "").startswith("vu seulement") else RED
            _poly(img, c, col, i)
        w = VIEW_W // 2
        views.append(cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1]))))
    h = max(v.shape[0] for v in views)
    views = [cv2.copyMakeBorder(v, 0, h - v.shape[0], 0, 0, cv2.BORDER_CONSTANT) for v in views]
    for v, t in zip(views, ("GAUCHE", "DROITE")):
        cv2.putText(v, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)
    panel = np.zeros((34 * len(lines) + 12, VIEW_W, 3), np.uint8)
    for k, (text, col) in enumerate(lines):
        cv2.putText(panel, text, (10, 32 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return cv2.vconcat([panel, cv2.hconcat(views)])      # lignes EN HAUT : toujours visibles


def status_lines(m, tip_mm, swapped_calib, fps, extra, dt_ms=None):
    L = []
    n_common = len(set(m["ml"]) & set(m["mr"]))
    txt = f"1 CAMERAS     G {len(m['ml'])} marqueurs | D {len(m['mr'])} | vus par les deux {n_common}"
    col = GREEN if n_common else RED
    if swapped_calib:
        txt, col = txt + "  | calibration : cameras INVERSEES (voir terminal)", RED
    elif m["dy"] and m["neg"] > len(m["dy"]) / 2:
        txt, col = txt + "  | disparite negative : echanger INDEX_LEFT / INDEX_RIGHT ?", RED
    L.append((txt, col))
    if m["dy"]:
        a = np.abs(m["dy"])
        med = float(np.median(a))
        hint = " -> cameras echangees, ou calibration d'un autre montage ?" if med > 30 else \
            f" | < 2 bon, > {MAX_EPIPOLAR_PX:g} rejete"
        L.append((f"2 CALIBRATION ecart vertical G/D median {med:.1f} px (max {a.max():.1f})" + hint,
                  GREEN if med < 2 else ORANGE if med <= MAX_EPIPOLAR_PX else RED))
    else:
        L.append(("2 CALIBRATION aucun marqueur vu par les deux cameras", RED))
    for k, name in ((3, "plaque"), (4, "aiguille")):
        pose = m["poses"][name]
        if pose is not None:
            txt = (f"{k} {name.upper():11s} STEREO {len(pose.used_ids)} marq. | ecart modele "
                   f"{pose.rms_mm:.2f} mm")
            if name == "plaque" and m["plate_side"] is not None:
                txt += f" | marqueur mesure {m['plate_side']:.2f} mm (vrai {m['plate_side_true']:.2f})"
            weak = name == "aiguille" and len(pose.used_ids) < 2
            if weak:
                txt += " | 1 SEUL marqueur : orientation peu fiable, tourner l'aiguille"
            L.append((txt, ORANGE if weak else GREEN))
        elif name == "plaque" and m["plate_used"] is not None:
            L.append((f"3 PLAQUE      pas vue cette image ({m['why'][name]}) -> derniere pose gardee", ORANGE))
        else:
            L.append((f"{k} {name.upper():11s} PAS DE STEREO : {m['why'][name]}", RED))
    if tip_mm is None:
        L.append(("5 POINTE      pivot.npz absent : faire le pivot (P) dans suivi_stereo.py", RED))
    elif "hauteur" in m:
        h = m["hauteur"]
        L.append((f"5 POINTE      hauteur au-dessus de la plaque {h:6.1f} mm | sous la surface "
                  f"{PLATE_TO_SKIN_MM - h:6.1f} mm",
                  ORANGE if len(m["poses"]["aiguille"].used_ids) < 2 else GREEN))
    else:
        L.append(("5 POINTE      il faut la plaque ET l'aiguille en stereo", RED))
    gap = "" if dt_ms is None else f" | ecart G/D {dt_ms:3.0f} ms"
    L.append((f"{fps:4.1f} img/s{gap} | M = mesure {MEASURE_S:g} s | P = pivot | R = CSV | S = capture | Q = quitter   {extra}",
              WHITE))
    return L


def fmt(v):
    return "" if v is None else f"{v:.3f}".replace(".", ",")


class LatestPair:
    """Chaque caméra est lue en continu dans son propre fil et seule sa DERNIÈRE image est gardée.
    Sans ça, OpenCV rend les images en attente dans le tampon du pilote : le retard s'accumule
    (le calcul ne suit qu'environ 4 images/s) et les images G et D d'une paire peuvent dater de
    moments différents, ce qui fausse la stéréo dès que l'aiguille bouge."""

    def __init__(self, caps, max_gap_s=0.5):
        self.grab = [trk.FrameGrabber(c) for c in caps]
        self.last_n, self.dt_ms, self.max_gap_s = 0, 0.0, max_gap_s

    def read(self, timeout=1.0):
        """(gauche, droite, None) ou (None, None, caméra perdue)."""
        left, t_l, self.last_n = self.grab[0].read(self.last_n, timeout)
        if left is None:
            return None, None, "gauche"
        g = self.grab[1]
        t_end = time.perf_counter() + timeout
        while True:                                  # au démarrage, la droite peut arriver après
            with g.lock:
                right, t_r = g.frame, g.t
            if right is not None or time.perf_counter() > t_end:
                break
            time.sleep(0.005)
        if right is None or abs(t_l - t_r) > self.max_gap_s:
            return None, None, "droite"
        self.dt_ms = abs(t_l - t_r) * 1000.0
        return left, right, None

    def close(self):
        for g in self.grab:
            g.stop()


def pivot_finish(poses, folder):
    """Calcule le pivot, l'enregistre s'il est bon, et renvoie le message à afficher."""
    if len(poses) < PIVOT_MIN_POSES:
        msg = f"PIVOT refuse : {len(poses)} poses (il en faut {PIVOT_MIN_POSES}, aiguille >= 2 marqueurs)"
        print(msg)
        return msg
    tip, q, rms, n, spread = pivot_solve(poses)
    print(f"Pivot : pointe (repere dodecaedre) = {np.round(tip, 1)} mm | ecart a l'axe Z "
          f"{np.hypot(tip[0], tip[1]):.1f} mm | residu {rms:.2f} mm | {n} poses | inclinaison {spread:.0f} deg")
    if spread < PIVOT_MIN_DEG:
        msg = f"PIVOT refuse : inclinaison {spread:.0f} deg (il faut {PIVOT_MIN_DEG:g})"
    elif rms > PIVOT_MAX_RMS_MM:
        msg = f"PIVOT refuse : residu {rms:.2f} mm > {PIVOT_MAX_RMS_MM:g} (la pointe a glisse ?)"
    else:
        np.savez(os.path.join(folder, "pivot.npz"), tip=tip / 1000.0, rms=rms / 1000.0, forme=trk.TOOL_SHAPE)
        msg = f"PIVOT OK : residu {rms:.2f} mm, pointe a {np.linalg.norm(tip):.1f} mm du centre -> pivot.npz"
    print(msg)
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="stereo_params.npz")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    trk.OUTPUT_DIR = here
    params = np.load(args.params if os.path.isabs(args.params) else os.path.join(here, args.params))
    rig = StereoRig(params, max_epipolar_error_px=MAX_EPIPOLAR_PX)
    swapped = bool(params["T"][0, 0] > 0)
    print(f"Calibration : baseline {rig.baseline:.1f} mm")
    if swapped:
        print("ATTENTION : cette calibration a ete faite avec les cameras INVERSEES (la 'gauche' est "
              "physiquement a droite). Echanger les dossiers calibration_images/left et right, "
              "relancer calibration_stereo.py, puis verifier le test de la main.")
    print(f"reglages.py : INDEX_LEFT = {R.INDEX_LEFT}, INDEX_RIGHT = {R.INDEX_RIGHT}")
    models = make_models()
    tip_mm = load_tip_mm(here)
    print("Pointe (pivot.npz) :", "absente" if tip_mm is None else np.round(tip_mm, 1), "mm")
    caps = R.open_pair()
    for side, key in ((0, "image_size_left"), (1, "image_size_right")):
        size = (int(caps[side].get(cv2.CAP_PROP_FRAME_WIDTH)), int(caps[side].get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if size != tuple(int(v) for v in params[key]):
            print(f"ATTENTION : camera {('gauche', 'droite')[side]} en {size}, calibree en {tuple(params[key])}")
    params_det = cv2.aruco.DetectorParameters()
    params_det.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(R.DICT, params_det)

    cv2.namedWindow("stereo simple", cv2.WINDOW_NORMAL)    # redimensionnable : tout reste visible
    cv2.resizeWindow("stereo simple", WINDOW_W, int(WINDOW_W * 0.55))
    plate_before, t_prev, fps, t_print = None, time.perf_counter(), 0.0, 0.0
    measure, measure_t0, csv, extra = None, 0.0, None, ""
    pivot = None                                       # poses enregistrées pendant le pivot
    fails = 0
    pair = LatestPair(caps)
    while True:
        left, right, lost = pair.read()
        if left is None:
            # image perdue (bande passante / alimentation USB, câble) : on réessaie au lieu de quitter
            fails += 1
            if fails in (1, 10):
                print(f"Plus d'image de la camera {lost} : verifier le cable / brancher les cameras"
                      " directement sur le PC, sans hub")
            if fails >= 100:
                print("Camera perdue depuis trop longtemps : arret")
                break
            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q")):
                break
            continue
        fails = 0
        t = time.perf_counter()
        m = mesurer(rig, models, detector, left, right, tip_mm, plate_before)
        if m["poses"]["plaque"] is not None:
            plate_before = m["poses"]["plaque"]
        fps = 0.8 * fps + 0.2 / max(t - t_prev, 1e-3)
        t_prev = t

        if measure is not None:
            measure.append(m.get("hauteur"))
            if t - measure_t0 >= MEASURE_S:
                h = np.array([v for v in measure if v is not None])
                extra = (f"mesure : {h.mean():.2f} +- {h.std():.2f} mm ({len(h)}/{len(measure)} images)"
                         if len(h) else "mesure : aucune hauteur (plaque + aiguille + pivot ?)")
                print(extra)
                measure = None
            else:
                extra = f"mesure en cours {t - measure_t0:.1f}/{MEASURE_S:g} s"
        if pivot is not None:
            pa = m["poses"]["aiguille"]
            if "rel" in m and len(pa.used_ids) >= 2:
                pivot.append(m["rel"])
            spread = max((rot_deg(pivot[0][0], R) for R, _ in pivot), default=0.0)
            extra = f"PIVOT : {len(pivot)} poses, inclinaison {spread:.0f} deg -> P pour finir"
        if csv is not None:
            pa, pp = m["poses"]["aiguille"], m["poses"]["plaque"]
            p = m.get("pointe_plaque")
            csv.write(";".join([fmt(t - csv_t0), str(int(pp is not None)),
                                str(len(pp.used_ids) if pp else 0), str(int(pa is not None)),
                                str(len(pa.used_ids) if pa else 0), fmt(pa.rms_mm if pa else None),
                                fmt(float(np.median(np.abs(m["dy"]))) if m["dy"] else None),
                                *(fmt(v) for v in (p if p is not None else (None,) * 3)),
                                fmt(m.get("hauteur"))]) + "\n")

        lines = status_lines(m, tip_mm, swapped, fps, extra, pair.dt_ms)
        if t - t_print >= 1.0:                             # aussi dans le terminal, 1 fois/s
            print("   ".join(" ".join(txt.split()) for txt, _ in lines[3:5]))
            t_print = t
        view = draw(left, right, m, lines)
        cv2.imshow("stereo simple", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("m"), ord("M")):
            measure, measure_t0 = [], t
            print(f"Mesure de {MEASURE_S:g} s : ne touche plus a rien")
        if key in (ord("p"), ord("P")):
            if pivot is None:
                pivot = []
                print("Pivot : pointe dans un petit creux FIXE, incline l'aiguille dans tous les sens"
                      f" (au moins {PIVOT_MIN_DEG:g} deg), sans que la pointe glisse, puis P")
            else:
                extra = pivot_finish(pivot, here)
                tip_mm = load_tip_mm(here)
                pivot = None
        if key in (ord("s"), ord("S")):
            folder = os.path.join(here, "captures")
            os.makedirs(folder, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            for name, img in (("gauche", left), ("droite", right), ("vue", view)):
                cv2.imwrite(os.path.join(folder, f"{stamp}_{name}.png"), img)
            extra = f"captures/{stamp}_*.png enregistrees"
            print("Captures enregistrees :", os.path.join(folder, stamp + "_{gauche,droite,vue}.png"))
        if key in (ord("r"), ord("R")):
            if csv is None:
                name = os.path.join(here, time.strftime("simple_%Y%m%d_%H%M%S.csv"))
                csv, csv_t0 = open(name, "w", encoding="utf-8"), t
                csv.write("t_s;plaque_ok;n_plaque;aiguille_ok;n_aiguille;ecart_modele_mm;"
                          "ecart_vertical_px;x_mm;y_mm;z_mm;hauteur_mm\n")
                print("Enregistrement :", name)
                extra = "ENREGISTREMENT"
            else:
                csv.close()
                csv, extra = None, ""
                print("Enregistrement arrete")
    if csv is not None:
        csv.close()
    pair.close()                                       # arrête les fils et libère les caméras
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
