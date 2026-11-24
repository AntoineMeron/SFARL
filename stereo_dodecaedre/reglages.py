"""
Réglages COMMUNS à tous les scripts stéréo (capture, calibration, contrôle, suivi).

La calibration n'est valable que si les caméras gardent exactement le même état
pendant la capture des images de calibration et pendant les mesures : même
position, même résolution, MÊME MISE AU POINT.
"""

import os

import cv2

# --- Caméras -----------------------------------------------------------------
# « Gauche » / « droite » = position PHYSIQUE vue de derrière les caméras.
# Vérification : masquer la caméra de gauche -> l'image de GAUCHE devient noire.
INDEX_LEFT, INDEX_RIGHT = 1, 2
# Résolutions (format 4:3 = champ complet du capteur). Les deux peuvent différer.
# Montage ACTUEL : deux caméras 8 MP rolling shutter identiques.
SIZE_LEFT = (1600, 1200)       # caméra 8 MP (sinon (2048, 1536) ou (1280, 960))
SIZE_RIGHT = (1600, 1200)      # caméra 8 MP
GLOBAL_SHUTTER = None          # aucune pour l'instant
# Quand l'Arducam IMX296 global shutter arrivera : la mettre à GAUCHE avec
# SIZE_LEFT = (1456, 1088), GLOBAL_SHUTTER = "gauche", puis REFAIRE toute la calibration.
# Mise au point fixe par caméra (None = autofocus seulement coupé). À régler avec
# capture_charuco.py (touches f / g), puis à ne plus toucher.
FOCUS_LEFT = None
FOCUS_RIGHT = None

# --- Mire de calibration ChArUco (planche de l'autre groupe, Aruco.py) ---------
# Mesurer après impression : côté d'une case et côté d'un marqueur.
CHARUCO_SQUARES = (7, 5)       # cases (colonnes, lignes)
CHARUCO_SQUARE_MM = 30.0
CHARUCO_MARKER_MM = 22.0

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# --- Planche « peau » posée sur le fantôme (planche_peau.py) -------------------
# ids 11 à 19 : libres (sonde 0-10, plaque 20-31, aiguille 32-42).
SKIN_BOARD = (3, 3)            # marqueurs (colonnes, lignes)
SKIN_MARKER_MM = 20.0          # côté du carré noir, MESURÉ après impression
SKIN_SEP_MM = 5.0              # espace entre deux marqueurs
SKIN_FIRST_ID = 11
SKIN_THICKNESS_MM = 0.2        # épaisseur papier + colle : le plan de peau est sous la planche


def charuco_board():
    return cv2.aruco.CharucoBoard(CHARUCO_SQUARES, CHARUCO_SQUARE_MM / 1000,
                                  CHARUCO_MARKER_MM / 1000, DICT)


def skin_board():
    import numpy as np
    n = SKIN_BOARD[0] * SKIN_BOARD[1]
    return cv2.aruco.GridBoard(SKIN_BOARD, SKIN_MARKER_MM / 1000, SKIN_SEP_MM / 1000, DICT,
                               np.arange(SKIN_FIRST_ID, SKIN_FIRST_ID + n, dtype=np.int32))


# --- Ouverture des caméras ---------------------------------------------------------

def open_camera(index, size, focus):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if focus is not None:
        cap.set(cv2.CAP_PROP_FOCUS, focus)
    if not cap.isOpened():
        raise RuntimeError(f"Camera {index} introuvable (fermer les autres logiciels qui l'utilisent)")
    return cap


def open_pair():
    """Ouvre les deux caméras et affiche ce qu'elles fournissent RÉELLEMENT."""
    caps = [open_camera(INDEX_LEFT, SIZE_LEFT, FOCUS_LEFT),
            open_camera(INDEX_RIGHT, SIZE_RIGHT, FOCUS_RIGHT)]
    for name, cap, size in zip(("gauche", "droite"), caps, (SIZE_LEFT, SIZE_RIGHT)):
        ok, frame = cap.read()
        got = (frame.shape[1], frame.shape[0]) if ok else (0, 0)
        print(f"camera {name} : {got[0]}x{got[1]} (demande {size[0]}x{size[1]}), "
              f"autofocus={cap.get(cv2.CAP_PROP_AUTOFOCUS):g} (2 = manuel sous Windows), "
              f"focus={cap.get(cv2.CAP_PROP_FOCUS):g}, {cap.get(cv2.CAP_PROP_FPS):g} images/s")
        if got != size:
            print(f"  ATTENTION : la camera {name} ne fournit pas {size[0]}x{size[1]}. "
                  "Choisir une autre resolution dans reglages.py (meme format 4:3 si possible).")
    return caps


def read_pair(caps):
    """grab() sur les deux PUIS retrieve() : prises de vue au plus près dans le temps."""
    if not (caps[0].grab() and caps[1].grab()):
        return None, None
    return caps[0].retrieve()[1], caps[1].retrieve()[1]


def change_focus(caps, delta, side=None):
    """Modifie la mise au point (des deux caméras, ou d'une seule : side = 0 ou 1)."""
    for k, cap in enumerate(caps):
        if side is None or side == k:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, cap.get(cv2.CAP_PROP_FOCUS) + delta)
    print("focus gauche / droite :", [cap.get(cv2.CAP_PROP_FOCUS) for cap in caps],
          "-> quand c'est net, recopier dans FOCUS_LEFT / FOCUS_RIGHT (reglages.py)")
