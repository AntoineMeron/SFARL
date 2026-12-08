"""
Capture des paires d'images de calibration avec la planche ChArUco.

Avantage du ChArUco sur le damier : chaque coin est identifié, donc la planche peut être
PARTIELLEMENT visible ; on peut couvrir les bords et les coins de l'image même à 25 cm.

Touches : s = sauvegarder la paire (au moins MIN_COMMON coins vus par les deux caméras)
          f / g = mise au point caméra GAUCHE (moins / plus)
          k / l = mise au point caméra DROITE (moins / plus)
          - / + = exposition des DEUX caméras (plus courte / plus longue)
          q = quitter

Mise au point : à régler UNE FOIS, AVANT la première photo (« nettete » maximale), puis
recopier les valeurs dans FOCUS_LEFT / FOCUS_RIGHT (reglages.py). Dès qu'une paire est
enregistrée, les touches de mise au point sont bloquées.

Exposition : la plus COURTE possible (moins de flou) tant que « lum » reste vers 90-160 et
« sat » proche de 0 % sur la planche. Trop sombre -> ajouter de la lumière avant de rallonger.
Recopier ensuite la valeur dans EXPOSURE_LEFT / EXPOSURE_RIGHT. L'exposition peut être
changée à tout moment : elle n'influence pas la calibration.

Conseils : planche rigide et plane, IMMOBILE au moment de 's', bon éclairage ; varier les
inclinaisons (±30-45°) et couvrir toute l'image, bords et coins compris (contours gris).
Retirer les dodécaèdres du champ (la planche utilise aussi les ids 0 à 16).
"""

import os
import shutil
import time

import cv2
import numpy as np

import reglages as R
from stereo_core import detect_charuco, make_charuco_detector

MIN_COMMON = 12                # coins vus par les deux caméras pour accepter une paire
FOLDER = "calibration_images"
FOCUS_FILE = os.path.join(FOLDER, "focus.txt")


def sharpness(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def archive_old_pairs():
    """Les paires d'une session précédente (autre mise au point, caméras déplacées...) ne
    doivent PAS être mélangées aux nouvelles : on propose de les ranger dans un sous-dossier
    archive_..., que calibration_stereo.py ne lit pas."""
    old = [f for f in os.listdir(os.path.join(FOLDER, "left")) if f.endswith(".png")]
    if not old:
        return
    print(f"\n{len(old)} paires d'une session precedente sont dans {FOLDER}.")
    print("Si les cameras, leur ecart ou la mise au point ont change depuis, elles faussent la calibration.")
    rep = input("Les archiver et repartir de zero ? [O/n] ").strip().lower()
    if rep in ("n", "non", "no"):
        print("-> les nouvelles paires seront AJOUTEES aux anciennes")
        return
    dest = os.path.join(FOLDER, "archive_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dest)
    for sub in ("left", "right"):
        shutil.move(os.path.join(FOLDER, sub), os.path.join(dest, sub))
        os.makedirs(os.path.join(FOLDER, sub))
    if os.path.exists(FOCUS_FILE):
        shutil.move(FOCUS_FILE, os.path.join(dest, "focus.txt"))
    print(f"-> anciennes paires rangees dans {dest}")


def main():
    os.makedirs(os.path.join(FOLDER, "left"), exist_ok=True)
    os.makedirs(os.path.join(FOLDER, "right"), exist_ok=True)
    archive_old_pairs()
    caps = R.open_pair()
    detector = make_charuco_detector(R.charuco_board())
    index = len([f for f in os.listdir(os.path.join(FOLDER, "left")) if f.endswith(".png")])
    hulls = ([], [])

    while True:
        frames = R.read_pair(caps)
        if frames[0] is None:
            print("Erreur de lecture camera")
            break
        det = [detect_charuco(detector, f) for f in frames]
        n = [0 if d[0] is None else len(d[0]) for d in det]
        common = 0 if min(n) == 0 else len(np.intersect1d(det[0][0], det[1][0]))
        ok = common >= MIN_COMMON

        previews = []
        for side, (frame, (ids, pts)) in enumerate(zip(frames, det)):
            scale = 450 / frame.shape[0]
            p = cv2.resize(frame, (int(frame.shape[1] * scale), 450))
            for h in hulls[side]:
                cv2.polylines(p, [(h * scale).astype(np.int32)], True, (160, 160, 160), 1)
            if ids is not None:
                for q in pts * scale:
                    cv2.circle(p, (int(q[0]), int(q[1])), 3, (0, 255, 0) if ok else (0, 0, 255), -1)
            cap = caps[side]
            cv2.putText(p, f"nettete {sharpness(frame):.0f}  focus {cap.get(cv2.CAP_PROP_FOCUS):g}"
                           f"  coins {n[side]}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            lum, sat = R.brightness(frame)
            good = 90 <= lum <= 160 and sat < 1.0
            cv2.putText(p, f"expo {cap.get(cv2.CAP_PROP_EXPOSURE):g}  lum {lum:.0f}  sat {sat:.1f}%",
                        (10, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if good else (0, 165, 255), 2)
            previews.append(p)
        msg = f"paires : {index} | coins communs {common} " + ("-> s" if ok else f"(min {MIN_COMMON})")
        if index > 0:
            msg += " | mise au point VERROUILLEE"
        cv2.putText(previews[0], msg, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if ok else (0, 0, 255), 2)
        h = max(p.shape[0] for p in previews)
        cv2.imshow("Capture ChArUco", cv2.hconcat([cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0,
                                                                       cv2.BORDER_CONSTANT) for p in previews]))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if not ok:
                print(f"Paire REFUSEE : {common} coins communs (il en faut {MIN_COMMON})")
                continue
            if index == 0:
                with open(FOCUS_FILE, "w") as f:
                    f.write(" ".join(f"{c.get(cv2.CAP_PROP_FOCUS):g}" for c in caps))
            cv2.imwrite(os.path.join(FOLDER, "left", f"{index:02d}.png"), frames[0])
            cv2.imwrite(os.path.join(FOLDER, "right", f"{index:02d}.png"), frames[1])
            for side in (0, 1):
                hulls[side].append(cv2.convexHull(det[side][1].astype(np.float32)).reshape(-1, 2))
            print(f"Paire {index} sauvegardee ({common} coins communs)")
            index += 1
        elif key in (ord("f"), ord("g"), ord("k"), ord("l")):
            if index > 0:
                print("Mise au point VERROUILLEE : des paires sont deja enregistrees. Pour la changer,"
                      " videz calibration_images/left et right puis relancez.")
            else:
                side = 0 if key in (ord("f"), ord("g")) else 1
                R.change_focus(caps, +5 if key in (ord("g"), ord("l")) else -5, side)
        elif key in (ord("+"), ord("="), ord("-")):
            R.change_exposure(caps, -1 if key == ord("-") else +1)
        elif key == ord("q"):
            break

    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
