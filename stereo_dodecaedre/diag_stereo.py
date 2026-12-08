"""
Diagnostic : POURQUOI le suivi affiche « mono » au lieu de « stereo » ?

Ne modifie rien. Ouvre les deux caméras comme suivi_stereo.py, analyse ~40 paires d'images
et affiche, pour la plaque et les dodécaèdres, ce qui bloque la stéréo :
  - marqueur vu par une seule caméra ;
  - « disparité négative »      -> caméras gauche / droite inversées ;
  - écart vertical G/D > 5 px   -> la calibration ne correspond plus aux caméras ;
  - écart au modèle trop grand  -> échelle fausse (taille de case ChArUco, taille des
                                   marqueurs) ou géométrie du dodécaèdre.

    python diag_stereo.py [--params stereo_params.npz] [--paires 40]

Pendant l'analyse : plaque fantôme et dodécaèdre bien visibles par les DEUX caméras,
immobiles.
"""

import argparse
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

import poc_tracking_aruco as trk
import reglages as R
import suivi_stereo as SS
from stereo_core import StereoRig, estimate_object_pose, markers_to_dict

OBJETS = ("fantome", "aiguille", "sonde")


def side_mm(c):
    c = np.asarray(c, float)
    return float(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).mean())


def analyse(tracker, pairs):
    """pairs : liste de (image gauche, image droite). Renvoie le texte du diagnostic."""
    rig, models = tracker.rig, tracker.models
    owner = {i: n for n in OBJETS for i in models[n]}
    reasons = defaultdict(Counter)                   # objet -> raison -> nombre
    dy, disp, ratio = [], [], defaultdict(list)       # écarts vertical / horizontal, taille mesurée/modèle
    poses = defaultdict(Counter)
    centers = [np.zeros(3), np.array([rig.baseline, 0.0, 0.0])]
    seen = Counter()
    for left, right in pairs:
        det = [tracker.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[:2]
               for img in (left, right)]
        ml, mr = markers_to_dict(*det[0]), markers_to_dict(*det[1])
        for i in set(ml) & set(mr):
            if i in owner and rig.valid(0, ml[i]) and rig.valid(1, mr[i]):
                cl, cr = rig.rect(0, ml[i]), rig.rect(1, mr[i])
                dy.append(float(np.mean(cl[:, 1] - cr[:, 1])))
                disp.append(float(np.mean(cl[:, 0] - cr[:, 0])))
        rejected = {}
        sm = rig.triangulate_markers(ml, mr, rejected)
        for i in set(ml) | set(mr):
            if i not in owner:
                continue
            n = owner[i]
            seen[n] += 1
            if i in sm:
                reasons[n]["triangule (OK)"] += 1
                ratio[n].append(sm[i].measured_side_mm / side_mm(models[n][i]))
            else:
                why = rejected.get(i, "?")
                reasons[n]["ecart vertical > 5 px" if why.startswith("ecart vertical") else why] += 1
        for n in OBJETS:
            if not any(i in sm for i in models[n]):
                continue
            max_rms = SS.MAX_RMS_PLATE_MM if n == "fantome" else SS.MAX_RMS_TOOL_MM
            pose = estimate_object_pose(sm, models[n], centers, max_rms, SS.MIN_FACING_COS)
            if pose is None:
                poses[n]["ECHEC : tous les marqueurs s'ecartent du modele de plus de "
                         f"{max_rms:g} mm"] += 1
            else:
                poses[n][f"stereo OK ({len(pose.used_ids)} marqueurs)"] += 1
                for why in pose.dropped.values():
                    poses[n]["  marqueur ecarte : " + why.split(" (")[0].split(" 0")[0]
                             .split(" 1")[0].split(" 2")[0]] += 1

    L = [f"\n===== DIAGNOSTIC STEREO ({len(pairs)} paires) ====="]
    verdict = []
    if dy:
        neg = 100.0 * np.mean(np.array(disp) <= 0)
        L.append(f"Marqueurs vus par les 2 cameras : ecart vertical G/D median {np.median(dy):+.1f} px"
                 f" (max {np.max(np.abs(dy)):.1f}) | disparite negative : {neg:.0f} %")
        if neg > 50:
            verdict.append("CAMERAS INVERSEES par rapport a la calibration (disparite negative). "
                           "Verifier INDEX_LEFT / INDEX_RIGHT dans reglages.py ET que "
                           "stereo_params.npz a ete recalcule APRES l'echange des dossiers left/right.")
        if np.median(np.abs(dy)) > 30:
            verdict.append("Ecart vertical ENORME : les cameras sont tres probablement ECHANGEES par "
                           "rapport a la calibration (Windows a pu changer leurs numeros). Faire le test "
                           "de la main devant la camera GAUCHE ; si c'est l'image droite qui noircit, "
                           "echanger INDEX_LEFT / INDEX_RIGHT (et FOCUS_) dans reglages.py, puis relancer.")
        elif np.median(np.abs(dy)) > 5:
            verdict.append("La calibration ne correspond plus aux cameras (ecart vertical > 5 px) : "
                           "cameras bougees depuis la calibration, ou mauvais stereo_params.npz.")
    else:
        verdict.append("AUCUN marqueur vu par les deux cameras en meme temps : rapprocher les "
                       "objets du centre, verifier que les 2 cameras regardent la meme zone.")
    for n in OBJETS:
        if not seen[n]:
            L.append(f"\n{n} : jamais vu")
            continue
        L.append(f"\n{n} :")
        for why, k in reasons[n].most_common():
            L.append(f"  {k:4d} x  {why}")
        if ratio[n]:
            r = float(np.median(ratio[n]))
            L.append(f"  taille des marqueurs mesuree / modele : {r:.3f}  (1.000 attendu)")
            if abs(r - 1) > 0.02:
                verdict.append(f"ECHELLE FAUSSE de {100 * (r - 1):+.1f} % sur '{n}' : verifier "
                               "CHARUCO_SQUARE_MM (case ChArUco mesuree a la regle) et la taille "
                               "reelle des marqueurs de cet objet.")
        for what, k in poses[n].most_common():
            L.append(f"  {k:4d} x  {what}")
    L.append("\nVERDICT :")
    L += [f"  - {v}" for v in verdict] or ["  - pas de blocage evident cote stereo (voir le detail ci-dessus)"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="stereo_params.npz")
    ap.add_argument("--paires", type=int, default=40)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    trk.OUTPUT_DIR = here
    params = np.load(args.params if os.path.isabs(args.params) else os.path.join(here, args.params))
    rig = StereoRig(params)
    print(f"stereo_params.npz : baseline {rig.baseline:.1f} mm, T = {np.round(params['T'].ravel(), 1)}"
          + ("  <- T[0] > 0 : cette calibration croit les cameras inversees" if params["T"][0, 0] > 0 else ""))
    print(f"reglages.py : INDEX_LEFT = {R.INDEX_LEFT}, INDEX_RIGHT = {R.INDEX_RIGHT}")
    caps = R.open_pair()
    size = tuple(int(v) for v in params["image_size_left"])
    tracker = SS.StereoTracker(rig, size)
    pairs = []
    print(f"Analyse de {args.paires} paires : plaque + dodecaedre visibles par les DEUX cameras...")
    while len(pairs) < args.paires:
        left, right = R.read_pair(caps)
        if left is None:
            break
        pairs.append((left, right))
        small = cv2.hconcat([cv2.resize(left, (640, 480)), cv2.resize(right, (640, 480))])
        cv2.putText(small, f"{len(pairs)}/{args.paires}  (gauche | droite)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("diagnostic stereo", small)
        cv2.waitKey(1)
    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()
    print(analyse(tracker, pairs))


if __name__ == "__main__":
    main()
