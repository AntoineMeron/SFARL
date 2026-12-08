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
# Si FOCUS_LEFT / FOCUS_RIGHT restent à None, on reprend la mise au point enregistrée par
# capture_charuco.py (calibration_images/focus.txt) : SANS cela, chaque lancement fige la
# mise au point là où l'autofocus s'est arrêté, et elle diffère de celle de la calibration.
_FOCUS_TXT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "calibration_images", "focus.txt")
if (FOCUS_LEFT is None or FOCUS_RIGHT is None) and os.path.exists(_FOCUS_TXT):
    try:
        with open(_FOCUS_TXT) as _f:
            _vals = [float(v) for v in _f.read().split()]
        FOCUS_LEFT = _vals[0] if FOCUS_LEFT is None else FOCUS_LEFT
        FOCUS_RIGHT = _vals[1] if FOCUS_RIGHT is None else FOCUS_RIGHT
    except (ValueError, IndexError):
        pass
# Exposition FIXE (temps de pose). En automatique, la caméra pose longtemps (1/30-1/60 s)
# -> flou dès que la main bouge, et chaque caméra choisit un temps différent.
# Valeurs Windows (DirectShow) : temps de pose = 2^valeur secondes
#   -5 = 31 ms   -6 = 16 ms   -7 = 8 ms   -8 = 4 ms   -9 = 2 ms   -10 = 1 ms
# Le plus court possible tant que les marqueurs restent bien contrastés : AJOUTER DE LA
# LUMIÈRE plutôt que rallonger. À régler avec capture_charuco.py (touches + / -).
# Changer l'exposition N'INVALIDE PAS la calibration (seules la mise au point, la
# résolution et la position comptent). None = exposition automatique.
# (Linux / V4L2 : l'unité est 0,1 ms, ex. 80 = 8 ms.)
EXPOSURE_LEFT = -7
EXPOSURE_RIGHT = -7
# Gain (amplification) : None = ne pas toucher. L'augmenter éclaircit sans flou mais
# ajoute du bruit (donc du tremblement des coins) : en dernier recours, après la lumière.
GAIN_LEFT = None
GAIN_RIGHT = None
# Images/s demandées à chaque caméra. Le suivi n'en traite qu'environ 4/s : 15 suffit et
# divise par 2 le débit USB par rapport à 30 (utile avec un hub USB 2.0). Sans effet sur la
# calibration. None = valeur par défaut de la caméra.
CAMERA_FPS = 15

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

def _is_v4l2(cap):
    try:
        return cap.getBackendName() == "V4L2"
    except cv2.error:
        return False


def set_exposure(cap, value, gain=None):
    """Exposition fixe (value) ou automatique (None). Renvoie False si la caméra refuse.
    Codes OpenCV du mode : DirectShow 1 = auto, 0.25 = manuel ; V4L2 3 = auto, 1 = manuel."""
    v4l2 = _is_v4l2(cap)
    if value is None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if v4l2 else 1)
        return True
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1 if v4l2 else 0.25)
    ok = cap.set(cv2.CAP_PROP_EXPOSURE, float(value))
    if gain is not None:
        cap.set(cv2.CAP_PROP_GAIN, float(gain))
    return bool(ok)


def change_exposure(caps, delta):
    """Exposition des deux caméras (+1 = deux fois plus long sous Windows)."""
    for cap in caps:
        cur = cap.get(cv2.CAP_PROP_EXPOSURE)
        # Windows : échelle en puissances de 2 -> +1 ; V4L2 : unité 0,1 ms -> x2
        new = max(1.0, round(cur * 2 ** delta)) if _is_v4l2(cap) else cur + delta
        set_exposure(cap, new)
    print("exposition gauche / droite :", [f"{c.get(cv2.CAP_PROP_EXPOSURE):g}" for c in caps],
          "-> quand c'est bon, recopier dans EXPOSURE_LEFT / EXPOSURE_RIGHT (reglages.py)")


def brightness(frame):
    """(niveau de gris moyen 0-255, % de pixels saturés à 250+)."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(g.mean()), 100.0 * float((g >= 250).mean())


def open_camera(index, size, focus, exposure=None, gain=None):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if CAMERA_FPS is not None:
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if focus is not None:
        cap.set(cv2.CAP_PROP_FOCUS, focus)
    if not cap.isOpened():
        raise RuntimeError(f"Camera {index} introuvable (fermer les autres logiciels qui l'utilisent)")
    if not set_exposure(cap, exposure, gain):
        print(f"  ATTENTION : la camera {index} refuse l'exposition manuelle ({exposure}) : "
              "elle reste en automatique.")
    return cap


def open_pair():
    """Ouvre les deux caméras et affiche ce qu'elles fournissent RÉELLEMENT."""
    caps = [open_camera(INDEX_LEFT, SIZE_LEFT, FOCUS_LEFT, EXPOSURE_LEFT, GAIN_LEFT),
            open_camera(INDEX_RIGHT, SIZE_RIGHT, FOCUS_RIGHT, EXPOSURE_RIGHT, GAIN_RIGHT)]
    for name, cap, size in zip(("gauche", "droite"), caps, (SIZE_LEFT, SIZE_RIGHT)):
        for _ in range(5):                     # laisser la caméra appliquer l'exposition
            ok, frame = cap.read()
        got = (frame.shape[1], frame.shape[0]) if ok else (0, 0)
        lum = f", luminosite {brightness(frame)[0]:.0f}/255" if ok else ""
        print(f"camera {name} : {got[0]}x{got[1]} (demande {size[0]}x{size[1]}), "
              f"autofocus={cap.get(cv2.CAP_PROP_AUTOFOCUS):g} (2 = manuel sous Windows), "
              f"focus={cap.get(cv2.CAP_PROP_FOCUS):g}, exposition={cap.get(cv2.CAP_PROP_EXPOSURE):g}"
              f"{lum}, {cap.get(cv2.CAP_PROP_FPS):g} images/s")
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
