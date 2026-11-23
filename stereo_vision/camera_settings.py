"""
Réglages COMMUNS à tous les scripts (capture, calibration, contrôle, mesure).

La calibration n'est valable que si les caméras sont exactement dans le même
état pendant la capture des images de calibration et pendant les mesures :
même résolution, et surtout MÊME MISE AU POINT. L'autofocus change la focale
d'une image à l'autre et rend la calibration fausse.
"""

import os

import cv2

# Damier de calibration (aussi utilisé comme plan de référence) : nombre de
# coins INTÉRIEURS (cases - 1 dans chaque sens) et côté d'une case MESURÉ au
# pied à coulisse après impression.
CHECKERBOARD = (7, 6)
SQUARE_SIZE = 20.0             # mm

INDEX_LEFT, INDEX_RIGHT = 1, 2
WIDTH, HEIGHT = 1920, 1080

# Mise au point fixe. None = on coupe seulement l'autofocus (la mise au point
# reste là où elle est, mais peut changer au redémarrage de la caméra).
# Pour la fixer : lancer capture.py, régler avec les touches f / g jusqu'à ce
# que le damier soit net, puis recopier la valeur affichée ici.
FOCUS = None


def open_camera(index):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if FOCUS is not None:
        cap.set(cv2.CAP_PROP_FOCUS, FOCUS)
    if not cap.isOpened():
        raise RuntimeError(f"Camera {index} introuvable")
    return cap


FOCUS_FILE = os.path.join("calibration_images", "focus.txt")


def open_pair():
    caps = [open_camera(INDEX_LEFT), open_camera(INDEX_RIGHT)]
    for name, cap in zip(("gauche", "droite"), caps):
        print(f"camera {name} : autofocus={cap.get(cv2.CAP_PROP_AUTOFOCUS):g} "
              f"(2 = manuel sous Windows), focus={cap.get(cv2.CAP_PROP_FOCUS):g}, "
              f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):g}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):g}")
    check_calibration_focus(caps)
    return caps


def save_calibration_focus(caps):
    """Mémorise la mise au point utilisée pendant la capture des images de calibration."""
    os.makedirs(os.path.dirname(FOCUS_FILE), exist_ok=True)
    with open(FOCUS_FILE, "w") as f:
        f.write(" ".join(f"{cap.get(cv2.CAP_PROP_FOCUS):g}" for cap in caps))


def check_calibration_focus(caps):
    """Avertit si la mise au point actuelle n'est plus celle de la calibration."""
    if not os.path.exists(FOCUS_FILE):
        return
    with open(FOCUS_FILE) as f:
        ref = [float(v) for v in f.read().split()]
    now = [cap.get(cv2.CAP_PROP_FOCUS) for cap in caps]
    if any(abs(a - b) > 0.5 for a, b in zip(ref, now)):
        print(f"ATTENTION : mise au point actuelle {now} differente de celle des images de "
              f"calibration {ref}. Mettez FOCUS = {ref[0]:g} dans camera_settings.py "
              "(ou refaites la calibration).")


def read_pair(caps):
    """grab() sur les deux PUIS retrieve() : prises de vue au plus près dans le temps."""
    if not (caps[0].grab() and caps[1].grab()):
        return None, None
    return caps[0].retrieve()[1], caps[1].retrieve()[1]


def change_focus(caps, delta):
    for cap in caps:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, cap.get(cv2.CAP_PROP_FOCUS) + delta)
    print("focus :", [cap.get(cv2.CAP_PROP_FOCUS) for cap in caps],
          "-> quand la nettete est maximale, recopier cette valeur dans FOCUS (camera_settings.py)")
