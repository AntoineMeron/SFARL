"""
POC repérage SFALR — ArUco / ChArUco + solvePnP (OpenCV >= 4.7, opencv-contrib-python)

    pip install opencv-contrib-python numpy

Modes :
    python poc_tracking_aruco.py cameras          (liste les numéros de caméra disponibles)
    python poc_tracking_aruco.py calib --cam 0 --out calib.npz
        --cam accepte aussi l'adresse d'un flux de téléphone : --cam http://192.168.1.20:4747/video
        ESPACE = capturer une vue (varier angles/distances, >= 15 vues)
        C      = lancer la calibration     Q = quitter
    python poc_tracking_aruco.py geometrie --cam 0 --calib calib.npz
        mesure la position RÉELLE de chaque marqueur des dodécaèdres (collage imparfait) :
        tourner lentement chaque dodécaèdre devant la caméra, le calcul se lance tout seul
        (--objet aiguille ou --objet sonde pour n'en mesurer qu'un ; C = calculer tout de suite).
        Résultat : geometrie_aiguille.npz / geometrie_sonde.npz, chargé automatiquement ensuite.
        Refaire ensuite les calibrations pivot (P) et axe (A) / repère sonde (1/2).
    python poc_tracking_aruco.py track --cam 0 --calib calib.npz [--exposure -7]
        P      = démarrer/arrêter l'enregistrement pivot (pointe aiguille dans un creux du socle)
        A      = démarrer/arrêter la calibration de l'axe de l'aiguille (rotation dans un guide)
        1 / 2  = palper un point de la face de la sonde / calculer le repère image de la sonde
        3 / 4  = palper un point de la surface du fantôme / calculer le plan de surface
        0      = effacer les points palpés en cours
        D      = diagnostic des supports (autocollant tourné / sur la mauvaise face, arête réelle) :
                 tourner lentement chaque dodécaèdre pendant 2 s pour montrer plusieurs faces
        R      = démarrer/arrêter l'enregistrement (orientation_*.csv + poses brutes poses_*.csv
                 pour le lissage hors ligne : python lissage_trajectoire.py poses_*.csv)
        M      = mesurer la stabilité   F = rechercher à nouveau la plaque   Q = quitter
        + / -  = exposition plus longue / plus courte (si --exposure est utilisé)

    Plaque fantôme (PLATE_FIXED = True) : cherchée au lancement, puis figée pour toute la mesure.

Calibrations conseillées, dans l'ordre : caméra (calib) -> pivot (P) -> axe aiguille (A)
-> repère sonde (1/2) -> surface du fantôme (3/4). Elles sont enregistrées à côté du script.

Fenêtres :
    - suivi                : image caméra + axes + valeurs (dont l'orientation relative)
    - grille 2D            : vue de dessus dans le repère de la plaque ; un cercle autour d'une croix
                             = objet immobile, affiché figé à la moyenne de ses mesures (USE_STABILIZER)
    - orientation relative : courbes de l'orientation aiguille / sonde et de la profondeur

Repères :
    - cam      : repère caméra
    - fantome  : plaque ArUco fixée au socle du fantôme (référence anatomique)
    - sonde / aiguille : support de marqueurs (dodécaèdre, ou cube : TOOL_SHAPE), origine au
                 centre, -Z vers la face de fixation sur l'instrument
                 dodécaèdres : sonde ids 0-10, aiguille ids 32-42 (dodecaedre.py)
    - S        : repère image de la sonde (xS latéral, yS hors plan, zS profondeur image)
    - F        : repère fixe du fantôme : e1, e2 dans la surface (e1 = x de la plaque projeté),
                 e3 = normale vers l'intérieur du fantôme ; z_F = profondeur sous la peau
Toutes les longueurs sont en mètres. MESURER les tailles réelles après impression.
"""
import argparse
import csv
import os
import sys
import threading
import time
from collections import deque

try:
    import cv2
    import cv2.aruco
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Dépendances manquantes. Installez-les avec : pip install opencv-contrib-python numpy"
    ) from exc

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# --- Planche de calibration ChArUco ---
CHARUCO_SQUARES = (7, 5)
CHARUCO_SQUARE_LEN = 0.030
CHARUCO_MARKER_LEN = 0.022

# --- Instruments (à adapter aux pièces réelles) ---
# Doit être IDENTIQUE à CUBE_EDGE_MM de Aruco.py ET à l'arête réelle mesurée au pied à coulisse
# (papier + colle compris) : 1 mm d'écart décale chaque marqueur de 1 mm dans le modèle.
CUBE_EDGE = 0.032            # arête du cube
CUBE_MARKER_LEN = 0.024      # côté imprimé du marqueur sur chaque face

# Forme des supports de marqueurs sur la sonde et l'aiguille : "dodecaedre" ou "cube"
TOOL_SHAPE = "dodecaedre"
# Dodécaèdres (dodecaedre.py) : arête de la pièce MESURÉE et côté imprimé des marqueurs
DODECA_EDGE = 0.0180         # arête du dodécaèdre MESURÉE au pied à coulisse (18,0 mm, 24/11/2026)
DODECA_MARKER_LEN = 0.0130   # côté du carré noir MESURÉ (13,0 mm ; 13,4 mm théorique dans dodecaedre.py)
if TOOL_SHAPE == "dodecaedre":
    PROBE_IDS_START = 0      # sonde    : ids 0..10  (5_dodecaedre_sonde.pdf)
    NEEDLE_IDS_START = 32    # aiguille : ids 32..42 (4_dodecaedre_aiguille.pdf)
else:
    PROBE_IDS_START = 0      # cube sonde    : ids 0..4
    NEEDLE_IDS_START = 5     # cube aiguille : ids 5..9
PHANTOM_IDS_START = 20       # plaque 4x3 -> ids 20..31

# Repère d'un support (cube ou dodécaèdre) : origine au centre, -Z = face de FIXATION sur
# l'instrument, +Z = face opposée ; dodécaèdre : +X vers la face F1.
# Centre de la face du transducteur dans le repère du support sonde (CAO / mesure)
P_PROBE_FACE = np.array([0.0, 0.0, -0.12])
# Repère image de la sonde S, exprimé dans le repère du support sonde. Par défaut :
#   xS = +X support : direction latérale de l'image (de l'encoche vers le côté opposé) ;
#                     dodécaèdre : +X = direction de la face F1
#   yS = -Y support : hors plan (normale au plan d'image)
#   zS = -Z support : profondeur dans l'image (vers le patient)      origine = P_PROBE_FACE
# Remplacé par la calibration par palpage (touches 1 et 2), qui mesure le vrai montage.
T_PROBE_DEFAULT = np.eye(4)
T_PROBE_DEFAULT[:3, :3] = np.diag([1.0, -1.0, -1.0])
T_PROBE_DEFAULT[:3, 3] = P_PROBE_FACE
T_probe = T_PROBE_DEFAULT.copy()     # repère S -> repère du support sonde
# Pointe de l'aiguille dans le repère du support aiguille (remplacée par la calibration pivot)
p_needle_tip = np.array([0.0, 0.0, -0.10])
# Direction de l'aiguille (vers la pointe), repère du support aiguille. Par défaut -Z ;
# remplacée par la calibration de rotation (touche A). La calibration pivot ne donne PAS l'axe.
needle_axis = np.array([0.0, 0.0, -1.0])
# Surface du fantôme dans le repère plaque : n.p + d = 0, n vers l'extérieur (touches 3 et 4)
skin_plane = None
calib_state = {"pivot": False, "axe": False, "sonde": False, "peau": False}
CALIB_FILES = {"pivot": "pivot.npz", "axe": "axe_aiguille.npz",
               "sonde": "repere_sonde.npz", "peau": "surface_fantome.npz"}

MAX_REPROJ_ERR_PX = 2.0      # au-delà, la pose est rejetée
MIN_FACING_COS = 0.26        # faces vues à plus de ~75° de biais ignorées
# Pondération continue des faces : poids 0 à MIN_FACING_COS, 1 à partir de FACE_FULL_COS (~66° de
# biais). Une face rasante, détectée une image sur deux, ne fait plus sauter la pose.
USE_FACE_WEIGHTS = True
FACE_FULL_COS = 0.40

# --- Plaque fantôme (mesurer après impression) ---
PHANTOM_MARKER_LEN = 0.030   # côté d'un marqueur de la plaque
PHANTOM_SEP = 0.006          # espace entre deux marqueurs

# --- Orientation relative aiguille / sonde ---
# Repère sonde (T_probe) et axe de l'aiguille (needle_axis) : voir plus haut.
# NE PAS prendre "centre du cube -> pointe" comme axe : un cube décalé de 10 mm de l'aiguille,
# pointe à 100 mm, donne déjà ~6° d'erreur (au-delà de la tolérance de 5° du classifieur).
PALPATE_FRAMES = 15              # images moyennées pour un point palpé
PALPATE_MAX_STD_MM = 1.0         # point refusé si la pointe a bougé davantage pendant la saisie
PALPATE_TIMEOUT_S = 3.0          # abandon si les objets ne sont pas vus assez longtemps
SPIN_MIN_DEG = 60.0              # rotation minimale autour de l'aiguille (calibration d'axe)
SPIN_MAX_RMS_DEG = 1.0           # résidu maximal accepté pour la calibration d'axe
ORIENT_HISTORY_S = 10.0          # durée affichée sur les courbes
ORIENT_PLOT_SIZE = (900, 560)    # largeur, hauteur de la fenêtre des courbes (pixels)
ORIENT_GAP_S = 0.25              # trou dans la courbe si pas de mesure pendant plus longtemps

# --- Grille 2D (vue de dessus, dans le repère de la plaque fantôme) ---
# Repère de la plaque : origine au coin haut-gauche du marqueur 20 (tel qu'imprimé),
# x vers le marqueur 23, y vers le marqueur 24, z vers le bas (dans la table).
GRID_RANGE_MM = (-60, 200, -60, 160)   # xmin, xmax, ymin, ymax affichés
GRID_SCALE = 3.0                       # pixels par mm
GRID_LOST_AFTER_S = 0.3                # au-delà, un objet qui n'est plus vu disparaît de la grille
GRID_ONLY_ON_PLATE = False             # True : n'afficher un objet que s'il est au-dessus de la plaque
GRID_PLATE_MARGIN_MM = 20              # tolérance autour de la plaque pour GRID_ONLY_ON_PLATE
# Point suivi sur chaque objet, dans le repère de son cube (0,0,0 = centre du cube)
GRID_POINT = {"sonde": np.zeros(3), "aiguille": np.zeros(3)}
GRID_COLORS = {"sonde": (0, 140, 255), "aiguille": (200, 60, 200)}   # BGR : orange, violet

# --- Optimisations (chacune peut être désactivée pour comparer avant/après) ---
FILTER = "lisse"             # "lisse" (recommandé), "oneeuro", "kalman" ou "aucun"
USE_PLATE_LOCK = True        # plaque moyennée puis figée : supprime son bruit, qui s'ajoute sinon à
                             # la profondeur et aux angles dans le repère fantôme. Caméra FIXE obligatoire ;
                             # si la plaque ou la caméra bouge, réapprentissage automatique (ou touche F).
PLATE_FIXED = True           # plaque cherchée UNE fois au début (moyenne de PLATE_LOCK_FRAMES images),
                             # puis figée jusqu'à la fin : plus jamais recherchée ni recalculée.
                             # Seule la touche F relance la recherche (si la caméra ou le fantôme a bougé).
USE_ROI = True               # recherche des marqueurs seulement autour des cubes déjà trouvés
USE_ARUCO3 = False           # détection ArUco3 (image réduite) : ~2x plus rapide, MAIS en test elle
                             # perd les marqueurs de moins de ~40 px (5 sur 17 manqués à 32 px).
                             # À n'activer que si les marqueurs des dodécaèdres font > 60 px à l'image.
ARUCO3_MIN_RATIO = 0.0       # plus petit marqueur cherché / plus grand côté de l'image
DISPLAY_FPS = 30.0           # fenêtres rafraîchies au plus N fois/s (la mesure tourne à pleine vitesse)
FULL_SCAN_EVERY_FIXED = 45   # plaque figée : scan complet seulement toutes les N images
# Exposition fixe (None = automatique). Valeur propre au pilote : DirectShow/Windows de -13 (court)
# à -1 (long), souvent -6 à -8 ; V4L2/Linux en 100 µs (ex. 80). Plus court = moins de flou de bougé.
CAM_EXPOSURE = None
CAM_GAIN = None              # gain fixe (None = automatique) : à monter si l'image est trop sombre
USE_THREAD = True            # acquisition caméra dans un fil séparé (toujours la dernière image)

# Filtre "lisse" : Kalman qui tient compte de la qualité de chaque mesure
SMOOTH_ACCEL_STD = 400.0     # mm/s² : plus petit = trajectoire plus lisse (mais un peu plus de retard)
SMOOTH_MEAS_GAIN = 1.5       # plus grand = on fait moins confiance à chaque mesure = plus lisse
SMOOTH_PX_NOISE = 0.3        # bruit minimal supposé sur les coins des marqueurs (pixels)
SMOOTH_ONE_FACE_PENALTY = 3.0  # une seule face vue = mesure moins fiable
SMOOTH_GATE = 4.0            # mesure ignorée si elle s'écarte de plus de N écarts-types (saut)
SMOOTH_GATE_RESET = 3        # ... sauf si cela se répète N images de suite (vrai déplacement)
SMOOTH_ROT_MIN_CUTOFF = 0.4  # Hz : lissage de l'orientation
SMOOTH_ROT_BETA = 0.03

# Filtre One Euro : lisse fortement à l'arrêt, presque pas en mouvement (pas de retard)
ONEEURO_MIN_CUTOFF = 0.5     # Hz : plus petit = plus stable à l'arrêt
ONEEURO_BETA = 0.3           # plus grand = moins de retard pendant les mouvements rapides
ONEEURO_MIN_CUTOFF_ROT = 0.5 # idem pour l'orientation
ONEEURO_BETA_ROT = 0.1
DEADBAND_MM = 0.0            # zone morte d'affichage (ex. 0.3) : ignore les variations plus petites

# Stabilisateur d'affichage (dernier étage avant l'écran, la grille et le CSV temps réel).
# Il compare une moyenne courte de la pose filtrée à la pose affichée, en unités du bruit mesuré
# direction par direction (z) :
#   z petit -> ce n'est que du bruit : l'affichage devient la moyenne des poses et se fige ;
#   z grand -> vrai mouvement : l'affichage suit la pose filtrée, d'autant plus vite que z est grand.
# Le gain varie continûment (pas de seuil brutal, pas de saut, pas d'état "verrouillé" qui pourrait
# rester bloqué pendant un geste lent). Le bruit est estimé en continu sur une fenêtre glissante,
# après retrait de la tendance : un geste lent ne le fausse pas, un tremblement de main y entre.
USE_STABILIZER = True
STAB_AVG_N = 5               # moyenne courte : nombre d'images (5 = 0,17 s à 30 images/s)
STAB_WIN_S = 1.5             # fenêtre d'estimation du bruit (s)
STAB_Z0 = 3.0                # en dessous de z0 : immobile (moyenne, affichage figé)
STAB_Z1 = 6.0                # au-dessus de z1 : suivi complet du geste
STAB_NOISE_RATE = 1 / 45     # vitesse d'adaptation de l'estimation du bruit (par image)
STAB_NOISE_GAIN = 1.3        # marge sur l'écart-type estimé (le retrait de tendance le sous-estime)
STAB_MIN_MM, STAB_MAX_MM = 0.08, 1.2     # bornes de l'écart-type du bruit en position (mm)
STAB_MIN_DEG, STAB_MAX_DEG = 0.08, 1.2   # ... et en orientation (deg)
STAB_INIT_MM, STAB_INIT_DEG = 0.5, 0.5   # bruit supposé au départ, avant estimation
STAB_N0 = 6                  # moyenne : poids de départ après un geste (petit = se pose plus vite)
STAB_N_MAX = 150             # moyenne glissante sur au plus N images (5 s à 30 images/s)
STAB_STILL_N = 20            # images sans mouvement avant d'afficher "immobile"

KALMAN_ACCEL_STD = 3000.0    # mm/s² : vivacité des gestes (plus grand = suit plus vite, lisse moins)
KALMAN_MEAS_STD = 0.8        # mm : bruit de mesure de la position
KALMAN_COAST_S = 0.2         # durée max de prédiction quand un cube n'est plus vu (tous filtres)
KALMAN_RESET_MM = 40.0       # saut au-delà duquel le filtre repart de zéro

PLATE_LOCK_FRAMES = 30       # nombre de poses moyennées avant de figer la plaque
PLATE_MAX_SAMPLES = 300      # la moyenne continue de s'affiner jusqu'à ce nombre de poses
PLATE_MOVE_MM = 4.0          # écart de position qui signale un déplacement de la plaque
PLATE_MOVE_DEG = 2.0         # écart d'angle qui signale un déplacement de la plaque
PLATE_MOVE_FRAMES = 10       # images consécutives en écart avant de recommencer l'apprentissage

ROI_MARGIN_PX = 50           # marge autour de la zone prévue d'un cube
FULL_SCAN_EVERY = 15         # recherche sur toute l'image toutes les N images
FULL_SCAN_LOST_EVERY = 4     # ... toutes les N images si un instrument est perdu

PIVOT_MAX_RMS_MM = 1.0       # au-delà, la calibration pivot est jugée mauvaise (avertissement)


# ---------------------------------------------------------------------------
CAM_SIZE = (1280, 720)       # modifiable avec --width / --height
OUTPUT_DIR = "."             # dossier des fichiers produits (remplacé par le dossier du script)


def parse_cam(value):
    """'0', '1'... -> numéro de caméra ; sinon adresse d'un flux (http://..., rtsp://...)."""
    v = str(value).strip()
    return int(v) if v.lstrip("-").isdigit() else v


def _backends():
    if sys.platform.startswith("win"):
        return [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"), (cv2.CAP_ANY, "auto")]
    if sys.platform == "darwin":
        return [(cv2.CAP_AVFOUNDATION, "AVFoundation"), (cv2.CAP_ANY, "auto")]
    return [(cv2.CAP_V4L2, "V4L2"), (cv2.CAP_ANY, "auto")]


def _try_open(cam, backend, fps):
    cap = cv2.VideoCapture(cam, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if isinstance(cam, int):              # sans effet sur un flux réseau
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_SIZE[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # indispensable : l'autofocus invalide la calibration
        set_exposure(cap, backend, CAM_EXPOSURE)
        if CAM_GAIN is not None:
            cap.set(cv2.CAP_PROP_GAIN, CAM_GAIN)
    for _ in range(10):                   # certaines caméras renvoient des images vides au début
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


CAM_BACKEND = None           # pilote de la caméra ouverte (pour régler l'exposition en cours de route)


def set_exposure(cap, backend, value):
    """Exposition manuelle fixe (value), ou automatique si value est None."""
    if value is None:
        return
    manual = 1 if backend == cv2.CAP_V4L2 else 0.25    # code « manuel » selon le pilote
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
    cap.set(cv2.CAP_PROP_EXPOSURE, float(value))


def open_camera(cam_id, fps=60):
    """Ouvre une caméra par son numéro, ou un flux de téléphone par son adresse
    (DroidCam : http://IP:4747/video, IP Webcam : http://IP:8080/video, RTSP : rtsp://...)."""
    global CAM_BACKEND
    cam = parse_cam(cam_id)
    if isinstance(cam, str):
        tries = [(cv2.CAP_FFMPEG, "FFmpeg"), (cv2.CAP_ANY, "auto")]
    else:
        tries = _backends()
    for backend, name in tries:
        cap = _try_open(cam, backend, fps)
        if cap is not None:
            ok, frame = cap.read()
            h, w = frame.shape[:2] if ok else (0, 0)
            print(f"Caméra {cam} ouverte via {name} : {w}x{h}"
                  + (f" | exposition fixe {CAM_EXPOSURE}" if CAM_EXPOSURE is not None else ""))
            CAM_BACKEND = backend
            return cap
    if isinstance(cam, int):                   # caméra absente : on cherche celles qui répondent
        print(f"Caméra {cam} introuvable. Recherche des caméras disponibles...")
        found = []
        for i in range(6):
            if i == cam:
                continue
            for backend, name in _backends():
                c = _try_open(i, backend, fps)
                if c is not None:
                    found.append((i, c, name))
                    break
        if found:
            print("  caméras qui répondent : " + ", ".join(str(i) for i, _, _ in found))
            choix = None
            if sys.stdin.isatty():
                rep = input(f"  Utiliser laquelle ? [Entrée = {found[0][0]}, n = arrêter] : ").strip().lower()
                if rep != "n":
                    choix = found[0][0] if rep == "" else (int(rep) if rep.isdigit() else None)
            for i, c, name in found:
                if i == choix:
                    print(f"Caméra {i} ouverte via {name}. ATTENTION : calib.npz doit avoir été fait avec"
                          " CETTE caméra, sinon refais 'calib' avec --cam " + str(i))
                    CAM_BACKEND = _backends()[[n for _, n in _backends()].index(name)][0]
                    return c
                c.release()
    hint = ("Vérifie que le téléphone et le PC sont sur le MÊME Wi-Fi, que l'application du téléphone"
            " est ouverte, et ouvre cette adresse dans un navigateur du PC pour tester."
            if isinstance(cam, str) else
            "Lance 'python poc_tracking_aruco.py cameras' pour voir les numéros disponibles, et ferme"
            " les autres logiciels qui utilisent la caméra (Teams, Zoom, appli Caméra, OBS...). Sur Mac :"
            " caméra externe branchée directement (sans hub) ? iPhone (Caméra de continuité) déverrouillé"
            " et à proximité ? Autorisation Caméra donnée au Terminal (Réglages > Confidentialité) ?")
    raise RuntimeError(f"Caméra {cam} : impossible d'obtenir une image. {hint}")


def list_cameras(max_index=8):
    """Essaie les numéros 0..max_index avec chaque pilote et affiche ceux qui donnent une image."""
    print("Recherche des caméras (quelques secondes)...")
    found = 0
    for i in range(max_index + 1):
        for backend, name in _backends():
            cap = _try_open(i, backend, 30)
            if cap is None:
                continue
            ok, frame = cap.read()
            cap.release()
            if ok:
                print(f"  --cam {i} : {frame.shape[1]}x{frame.shape[0]} (pilote {name})")
                found += 1
                break
    if not found:
        print("  Aucune caméra. Téléphone : lance son application (DroidCam, Iriun, Camo...) et,"
              " si elle installe un client PC, ouvre-le aussi ; ou utilise l'adresse du flux :"
              " --cam http://IP:4747/video")


def to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = np.asarray(tvec).ravel()
    return T


def apply(T, p):
    return T[:3, :3] @ p + T[:3, 3]


# ---------------------------------------------------------------------------
CUBE_FACE_NAMES = ("+Z", "+X", "-X", "+Y", "-Y")


def cube_faces(edge):
    """Faces du cube dans son repère : (centre c, u = droite du marqueur, v = haut, n = u x v)."""
    h = edge / 2
    faces = [((0, 0, h), (1, 0, 0), (0, 1, 0)),     # +Z
             ((h, 0, 0), (0, 1, 0), (0, 0, 1)),     # +X
             ((-h, 0, 0), (0, -1, 0), (0, 0, 1)),   # -X
             ((0, h, 0), (-1, 0, 0), (0, 0, 1)),    # +Y
             ((0, -h, 0), (1, 0, 0), (0, 0, 1))]    # -Y
    out = []
    for c, u, v in faces:
        c, u, v = (np.array(a, float) for a in (c, u, v))
        out.append((c, u, v, np.cross(u, v)))
    return out


def cube_board(first_id, edge, marker_len):
    """Cube avec un marqueur centré sur 5 faces (la face -Z sert à la fixation).
    Chaque face : centre c, axe u (droite du marqueur), axe v (haut du marqueur),
    normale sortante n = u x v. Ordre des coins ArUco : HG, HD, BD, BG.
    Vérifier à l'écran (drawFrameAxes) que chaque marqueur est collé dans le bon sens."""
    m = marker_len / 2
    obj_points = []
    for c, u, v, _ in cube_faces(edge):
        corners = [c - m * u + m * v, c + m * u + m * v,
                   c + m * u - m * v, c - m * u - m * v]
        obj_points.append(np.array(corners, dtype=np.float32))
    ids = np.arange(first_id, first_id + len(obj_points), dtype=np.int32)
    return cv2.aruco.Board(obj_points, DICT, ids)


PHI = (1 + 5 ** 0.5) / 2


def _rot_to(a, b):
    """Rotation qui amène le vecteur unitaire a sur b."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def dodeca_faces(edge):
    """Faces F0 à F10 du dodécaèdre (F11 = fixation, sans marqueur), au format de cube_faces().
    MÊME convention que dodecaedre.py (feuilles d'autocollants) : F0 = +Z ; F1 à F5 = couronne
    haute, F1 vers +X puis sens direct vu de dessus ; F6 à F10 = couronne basse, F6 sous F1/F2 ;
    haut des marqueurs latéraux vers F0, haut du marqueur de F0 vers F1."""
    s = edge / (2 / PHI)
    V = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    N = []
    for a in (-1, 1):
        for b in (-1, 1):
            V += [(0, a / PHI, b * PHI), (a / PHI, b * PHI, 0), (a * PHI, 0, b / PHI)]
            N += [(0, a * PHI, b), (b, 0, a * PHI), (a * PHI, b, 0)]
    V, N = np.array(V, float) * s, np.array(N, float)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    R = _rot_to(N[0], np.array([0.0, 0.0, 1.0]))
    V, N = V @ R.T, N @ R.T
    up = [i for i in range(12) if 0.3 < N[i, 2] < 0.6]
    az = np.arctan2(N[up[0], 1], N[up[0], 0])
    Rz = np.array([[np.cos(-az), -np.sin(-az), 0], [np.sin(-az), np.cos(-az), 0], [0, 0, 1]])
    V, N = V @ Rz.T, N @ Rz.T

    def azim(n):
        return round(float(np.degrees(np.arctan2(n[1], n[0]))), 6) % 360

    top = int(np.argmax(N[:, 2]))
    upper = sorted([i for i in range(12) if 0.3 < N[i, 2] < 0.6], key=lambda i: azim(N[i]))
    lower = sorted([i for i in range(12) if -0.6 < N[i, 2] < -0.3], key=lambda i: azim(N[i]))
    out = []
    for k, i in enumerate([top] + upper + lower):
        n = N[i]
        d = V @ n
        c = V[d > d.max() - 1e-9 * s].mean(axis=0)
        if k == 0:
            v = np.array([1.0, 0.0, 0.0])
        else:
            v = np.array([0.0, 0.0, 1.0]) - n[2] * n
            v /= np.linalg.norm(v)
        out.append((c, np.cross(v, n), v, n))
    return out


TOOL_EDGE = DODECA_EDGE if TOOL_SHAPE == "dodecaedre" else CUBE_EDGE
TOOL_MARKER_LEN = DODECA_MARKER_LEN if TOOL_SHAPE == "dodecaedre" else CUBE_MARKER_LEN
TOOL_FACE_NAMES = tuple(f"F{k}" for k in range(11)) if TOOL_SHAPE == "dodecaedre" else CUBE_FACE_NAMES
TOOL_TURN_STEP = 72 if TOOL_SHAPE == "dodecaedre" else 90   # rotations possibles d'un autocollant


def tool_faces():
    """Faces marquées du support utilisé (cube ou dodécaèdre)."""
    return dodeca_faces(TOOL_EDGE) if TOOL_SHAPE == "dodecaedre" else cube_faces(TOOL_EDGE)


def nominal_tool_obj():
    """Coins théoriques des marqueurs du support (N faces, 4 coins, 3), ordre ArUco HG, HD, BD, BG."""
    m = TOOL_MARKER_LEN / 2
    return np.array([[c - m * u + m * v, c + m * u + m * v, c + m * u - m * v, c - m * u - m * v]
                     for c, u, v, _ in tool_faces()], np.float64)


GEOM_FILES = {PROBE_IDS_START: "geometrie_sonde.npz", NEEDLE_IDS_START: "geometrie_aiguille.npz"}
geom_state = {}                  # first_id -> True si la géométrie mesurée est utilisée


def load_tool_obj(first_id, verbose=True):
    """Géométrie MESURÉE du support (mode geometrie) si elle existe et correspond au support
    actuel, sinon le modèle théorique."""
    obj = nominal_tool_obj()
    path = os.path.join(OUTPUT_DIR, GEOM_FILES.get(first_id, ""))
    geom_state[first_id] = False
    if first_id in GEOM_FILES and os.path.exists(path):
        d = np.load(path)
        if str(d["forme"]) == TOOL_SHAPE and d["obj"].shape == obj.shape \
                and abs(float(d["edge"]) - TOOL_EDGE) < 1e-6 and abs(float(d["marker"]) - TOOL_MARKER_LEN) < 1e-6:
            obj = d["obj"].astype(np.float64)
            geom_state[first_id] = True
            if verbose:
                print(f"  géométrie mesurée chargée : {GEOM_FILES[first_id]}")
        elif verbose:
            print(f"  {GEOM_FILES[first_id]} ignoré : mesuré avec d'autres dimensions (arête / marqueur)."
                  " Refaire le mode geometrie.")
    return obj


def tool_board(first_id, obj=None):
    """Planche ArUco du support dont le premier id est first_id (géométrie mesurée si disponible)."""
    if obj is None:
        obj = load_tool_obj(first_id)
    obj = [np.asarray(o, np.float32) for o in obj]
    return cv2.aruco.Board(obj, DICT, np.arange(first_id, first_id + len(obj), dtype=np.int32))


DIAG_FRAMES = 60                 # images analysées par le diagnostic (touche D)


def face_poses(first_id, corners, ids, K, dist, R_hint):
    """Pose (repère caméra) de chaque marqueur vu d'un cube, mesurée SEUL (sans le modèle du cube).
    Branche IPPE choisie par la normale attendue (insensible à un collage tourné dans son plan)."""
    out = {}
    if ids is None:
        return out
    faces = tool_faces()
    m = TOOL_MARKER_LEN / 2
    obj = np.array([[-m, m, 0], [m, m, 0], [m, -m, 0], [-m, -m, 0]], np.float64)
    for c, i in zip(corners, np.asarray(ids).ravel()):
        k = int(i) - first_id
        if not 0 <= k < len(faces):
            continue
        img = np.asarray(c, np.float64).reshape(4, 2)
        _, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        cands = [to_T(r, t) for r, t in zip(rvecs, tvecs)]
        if R_hint is not None:
            n_exp = R_hint @ faces[k][3]
            out[k] = max(cands, key=lambda T: T[:3, 2] @ n_exp)
        else:
            out[k] = cands[int(np.argmin(np.ravel(errs)))]
    return out


def _face_T(face):
    c, u, v, n = face
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([u, v, n]), c
    return T


class CubeDiag:
    """Compare les faces d'un cube deux à deux, chacune mesurée seule :
    - angle entre leurs normales (attendu 90° ou 180°) -> marqueur collé sur la mauvaise face ;
    - écart entre les orientations du cube qu'elles impliquent -> marqueur tourné dans son plan ;
    - arête estimée à partir des deux plans de marqueurs (marqueurs supposés centrés) ;
    - erreur de reprojection de chaque face dans le modèle complet -> face incohérente."""

    def __init__(self):
        self.active = False

    def start(self):
        self.active, self.n, self.pairs, self.reproj, self.seen = True, 0, {}, {}, {}

    def update(self, tracker, corners, ids, T):
        K, dist = tracker.K, tracker.dist
        faces = tool_faces()
        for name, first in (("sonde", PROBE_IDS_START), ("aiguille", NEEDLE_IDS_START)):
            R_hint = T[name][:3, :3] if name in T else None
            fp = face_poses(first, corners, ids, K, dist, R_hint)
            for k in fp:
                self.seen[(name, k)] = self.seen.get((name, k), 0) + 1
            if len(fp) >= 2:                   # erreur de chaque face dans le modèle complet
                obj, img = tracker.boards[name].matchImagePoints(corners, ids)
                if obj is not None and len(obj) >= 8:
                    obj = obj.reshape(-1, 4, 3).astype(np.float64)
                    sol = _solve(obj, img.reshape(-1, 4, 2).astype(np.float64), K, dist, None)
                    if sol is not None:
                        for blk, e in zip(obj, sol[3]):
                            k = int(np.argmin([np.linalg.norm(blk.mean(axis=0) - f[0]) for f in faces]))
                            self.reproj.setdefault((name, k), []).append(float(e))
            keys = sorted(fp)
            for a in range(len(keys)):
                for b in range(a + 1, len(keys)):
                    i, j = keys[a], keys[b]
                    Ti, Tj = fp[i], fp[j]
                    ni, nj = Ti[:3, 2], Tj[:3, 2]
                    Ci = Ti @ np.linalg.inv(_face_T(faces[i]))
                    Cj = Tj @ np.linalg.inv(_face_T(faces[j]))
                    rv = cv2.Rodrigues(Ci[:3, :3].T @ Cj[:3, :3])[0].ravel()
                    edge = np.nan
                    if abs(faces[i][3] @ faces[j][3]) < 0.9:         # faces non parallèles
                        # distance centre-face mesurée (marqueurs supposés centrés), ramenée à l'arête
                        dn = ni - nj
                        rho = float((Ti[:3, 3] - Tj[:3, 3]) @ dn / (dn @ dn))
                        edge = rho / float(np.linalg.norm(faces[i][0])) * TOOL_EDGE * 1000
                    self.pairs.setdefault((name, i, j), []).append(
                        (float(np.degrees(np.arccos(np.clip(ni @ nj, -1, 1)))), rv, edge))
        self.n += 1
        if self.n >= DIAG_FRAMES:
            self.report()
            self.active = False

    def report(self):
        faces = tool_faces()
        lab = lambda name, k: f"{TOOL_FACE_NAMES[k]} (id {k + (PROBE_IDS_START if name == 'sonde' else NEEDLE_IDS_START)})"
        print(f"\n=== Diagnostic des supports ({TOOL_SHAPE}, {self.n} images) ===")
        for name in ("sonde", "aiguille"):
            seen = {k: c for (nm, k), c in self.seen.items() if nm == name}
            if not seen:
                print(f"{name} : non vu")
                continue
            print(f"{name} : faces vues " + ", ".join(f"{lab(name, k)} {c}x" for k, c in sorted(seen.items())))
            rp = {k: np.median(v) for (nm, k), v in self.reproj.items() if nm == name}
            if rp:
                print("  erreur de reprojection dans le modèle complet : " + " | ".join(
                    f"{TOOL_FACE_NAMES[k]} {e:.2f} px" + (" <- incohérente" if e > 1.5 else "")
                    for k, e in sorted(rp.items())))
            problems, edges = [], []
            for (nm, i, j), vals in sorted(self.pairs.items()):
                if nm != name or len(vals) < 5:
                    continue
                ang_n = float(np.median([v[0] for v in vals]))
                rv = np.median([v[1] for v in vals], axis=0)
                ang_o = float(np.degrees(np.linalg.norm(rv)))
                edge = float(np.nanmedian([v[2] for v in vals])) if not np.all(np.isnan([v[2] for v in vals])) else np.nan
                exp_n = float(np.degrees(np.arccos(np.clip(faces[i][3] @ faces[j][3], -1, 1))))
                txt = (f"  {TOOL_FACE_NAMES[i]} / {TOOL_FACE_NAMES[j]} : normales {ang_n:5.1f} deg (attendu "
                       f"{exp_n:.0f}) | écart d'orientation {ang_o:5.1f} deg")
                if not np.isnan(edge):
                    txt += f" | arête estimée {edge:5.1f} mm"
                    edges.append(edge)
                print(txt + f"   ({len(vals)} images)")
                if abs(ang_n - exp_n) > 10:
                    problems.append(f"{lab(name, i)} ou {lab(name, j)} est collé sur la MAUVAISE face "
                                    f"(normales à {ang_n:.0f} deg au lieu de {exp_n:.0f})")
                elif ang_o > 15:
                    axis = rv / (np.linalg.norm(rv) + 1e-12)
                    k = j if abs(axis @ faces[j][3]) >= abs(axis @ faces[i][3]) else i
                    turn = int(round(ang_o / TOOL_TURN_STEP)) * TOOL_TURN_STEP
                    if any(p.startswith(lab(name, k) + " semble") for p in problems):
                        continue                 # face déjà signalée par une autre paire
                    problems.append(f"{lab(name, k)} semble collé TOURNÉ de ~{turn} deg dans son plan "
                                    f"(écart {ang_o:.0f} deg entre {TOOL_FACE_NAMES[i]} et {TOOL_FACE_NAMES[j]})")
                elif ang_o > 3:
                    problems.append(f"{TOOL_FACE_NAMES[i]} / {TOOL_FACE_NAMES[j]} : {ang_o:.1f} deg d'écart "
                                    f"(collage de travers ou support déformé)")
            if edges:
                e = float(np.median(edges))
                key = "DODECA_EDGE" if TOOL_SHAPE == "dodecaedre" else "CUBE_EDGE"
                print(f"  arête estimée (médiane) : {e:.1f} mm  | modèle {key} = {TOOL_EDGE * 1000:.1f} mm")
                if abs(e - TOOL_EDGE * 1000) > 0.7 * TOOL_EDGE / CUBE_EDGE + 0.3:
                    problems.append(f"arête réelle ~{e:.1f} mm : mesure la pièce au pied à coulisse et "
                                    f"corrige {key} (un marqueur décentré donne le même symptôme)")
            for p in problems:
                print("  -> " + p)
            if not problems and len(seen) >= 2:
                print("  -> support cohérent avec le modèle")
        print()


def phantom_board():
    return cv2.aruco.GridBoard((4, 3), PHANTOM_MARKER_LEN, PHANTOM_SEP, DICT,
                               np.arange(PHANTOM_IDS_START, PHANTOM_IDS_START + 12, dtype=np.int32))


def _solve(obj, img, K, dist, prev):
    """obj (N,4,3), img (N,4,2). Renvoie (rvec, tvec, err, err_par_marqueur) ou None."""
    o = obj.reshape(-1, 3)
    i = img.reshape(-1, 2)
    candidates = []
    if len(obj) == 1:
        # Une seule face visible : ambiguïté plane (2 poses possibles) -> on garde les deux
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(o, i, K, dist, flags=cv2.SOLVEPNP_IPPE)
        candidates += list(zip(rvecs, tvecs))
    else:
        ok, rvec, tvec = cv2.solvePnP(o, i, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            candidates.append((rvec, tvec))
    if prev is not None:
        ok, rvec, tvec = cv2.solvePnP(o, i, K, dist, prev[0].copy(), prev[1].copy(),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            candidates.append((rvec, tvec))
    if not candidates:
        return None
    R_prev = cv2.Rodrigues(prev[0])[0] if prev is not None else None
    best = None
    for rvec, tvec in candidates:
        proj, _ = cv2.projectPoints(o, rvec, tvec, K, dist)
        sq = np.sum((proj.reshape(-1, 2) - i) ** 2, axis=1)
        err = float(np.sqrt(np.mean(sq)))
        per_marker = np.sqrt(sq.reshape(-1, 4).mean(axis=1))
        jump_deg = 0.0
        if R_prev is not None:   # pénalise les sauts d'orientation par rapport à l'image précédente
            c = np.clip((np.trace(R_prev.T @ cv2.Rodrigues(rvec)[0]) - 1) / 2, -1.0, 1.0)
            jump_deg = float(np.degrees(np.arccos(c)))
        score = err + 0.02 * jump_deg
        if best is None or score < best[0]:
            best = (score, rvec, tvec, err, per_marker)
    return best[1:]


def _facing_cos(obj, rvec, tvec):
    """Cosinus de l'angle entre la normale de chaque face et la direction de la caméra."""
    R = cv2.Rodrigues(rvec)[0]
    t = np.asarray(tvec).ravel()
    u = obj[:, 1] - obj[:, 0]          # vers la droite du marqueur
    v = obj[:, 0] - obj[:, 3]          # vers le haut du marqueur
    n = np.cross(u, v)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n_cam = n @ R.T
    centers = obj.mean(axis=1) @ R.T + t
    to_cam = -centers / np.linalg.norm(centers, axis=1, keepdims=True)
    return np.sum(n_cam * to_cam, axis=1)


def _refine_weighted(obj, img, w, K, dist, rvec, tvec, iters=8):
    """Affinage de la pose par moindres carrés pondérés (Gauss-Newton) : w = poids par marqueur."""
    o, i = obj.reshape(-1, 3), img.reshape(-1, 2)
    W = np.repeat(w, 8)                          # 4 coins x 2 coordonnées par marqueur
    rvec = np.asarray(rvec, float).reshape(3, 1).copy()
    tvec = np.asarray(tvec, float).reshape(3, 1).copy()
    for _ in range(iters):
        proj, J = cv2.projectPoints(o, rvec, tvec, K, dist)
        r = (i - proj.reshape(-1, 2)).ravel()
        J = J[:, :6]
        A = J.T @ (J * W[:, None])
        try:
            d = np.linalg.solve(A + 1e-12 * np.trace(A) * np.eye(6), J.T @ (W * r))
        except np.linalg.LinAlgError:
            break
        rvec += d[:3].reshape(3, 1)
        tvec += d[3:].reshape(3, 1)
        if np.linalg.norm(d[:3]) < 1e-8 and np.linalg.norm(d[3:]) < 1e-9:
            break
    return rvec, tvec


def estimate_pose(board, corners, ids, K, dist, prev=None):
    """Pose outil -> caméra, robuste aux faces vues de biais et aux marqueurs aberrants.
    Renvoie (resultat, diagnostic) ; resultat = (rvec, tvec, erreur_px, n_faces, etendue) ou None."""
    if ids is None or len(ids) == 0:
        return None, "non detecte"
    obj, img = board.matchImagePoints(corners, ids)
    if obj is None or len(obj) < 4:
        return None, "non detecte"
    obj = obj.reshape(-1, 4, 3).astype(np.float64)
    img = img.reshape(-1, 4, 2).astype(np.float64)
    n_seen = len(obj)
    keep = np.arange(n_seen)

    sol = _solve(obj, img, K, dist, prev)
    # 1) On écarte les faces vues trop de biais (coins mal localisés)
    if sol is not None and len(keep) > 1:
        good = _facing_cos(obj[keep], sol[0], sol[1]) > MIN_FACING_COS
        if 0 < good.sum() < len(keep):
            keep = keep[good]
            sol = _solve(obj[keep], img[keep], K, dist, prev)
    # 2) On retire un par un les marqueurs aberrants
    while sol is not None and sol[2] > MAX_REPROJ_ERR_PX and len(keep) > 1:
        keep = np.delete(keep, int(np.argmax(sol[3])))
        sol = _solve(obj[keep], img[keep], K, dist, prev)

    if sol is None:
        return None, "echec solvePnP"
    rvec, tvec, err, _ = sol
    if USE_FACE_WEIGHTS and len(keep) > 1:
        x = np.clip((_facing_cos(obj[keep], rvec, tvec) - MIN_FACING_COS)
                    / (FACE_FULL_COS - MIN_FACING_COS), 0.0, 1.0)
        w = x * x * (3 - 2 * x)
        if w.sum() >= 0.5:                       # au moins l'équivalent d'une demi-face bien vue
            r2, t2 = _refine_weighted(obj[keep], img[keep], w, K, dist, rvec, tvec)
            proj, _ = cv2.projectPoints(obj[keep].reshape(-1, 3), r2, t2, K, dist)
            e2 = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img[keep].reshape(-1, 2)) ** 2, axis=1))))
            if np.isfinite(e2) and e2 < 2 * err + 0.5:     # garde-fou : l'affinage n'a pas divergé
                rvec, tvec, err = r2, t2, e2
    info = f"{len(keep)}/{n_seen} marq., err {err:.2f} px"
    if err > MAX_REPROJ_ERR_PX:
        return None, f"rejete ({info})"
    used = obj[keep].reshape(-1, 3)
    spread = float(np.linalg.norm(np.ptp(used, axis=0)))     # taille de la zone de marqueurs utilisée
    return (rvec, tvec, err, len(keep), spread), f"OK ({info})"


_GRID_BG = None                  # fond de la grille (quadrillage, plaque), dessiné une seule fois


def _grid_px(x, y):
    xmin, _, ymin, _ = GRID_RANGE_MM
    return int(round((x - xmin) * GRID_SCALE)), int(round((y - ymin) * GRID_SCALE))


def _grid_background():
    xmin, xmax, ymin, ymax = GRID_RANGE_MM
    s = GRID_SCALE
    W, H_grid = int((xmax - xmin) * s), int((ymax - ymin) * s)
    img = np.full((H_grid + 110, W, 3), 255, np.uint8)
    px = _grid_px

    # quadrillage : trait fin tous les 10 mm, plus marqué tous les 50 mm
    for x in range(int(np.ceil(xmin / 10) * 10), xmax + 1, 10):
        major = x % 50 == 0
        cv2.line(img, px(x, ymin), px(x, ymax), (170, 170, 170) if major else (225, 225, 225), 1)
        if major:
            cv2.putText(img, f"{x}", (px(x, ymin)[0] + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
    for y in range(int(np.ceil(ymin / 10) * 10), ymax + 1, 10):
        major = y % 50 == 0
        cv2.line(img, px(xmin, y), px(xmax, y), (170, 170, 170) if major else (225, 225, 225), 1)
        if major:
            cv2.putText(img, f"{y}", (3, px(xmin, y)[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    # contour de la plaque et axes du repère
    w_mm = (4 * PHANTOM_MARKER_LEN + 3 * PHANTOM_SEP) * 1000
    h_mm = (3 * PHANTOM_MARKER_LEN + 2 * PHANTOM_SEP) * 1000
    cv2.rectangle(img, px(0, 0), px(w_mm, h_mm), (200, 160, 60), 2)
    cv2.putText(img, "plaque fantome", (px(0, h_mm)[0], px(0, h_mm)[1] + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 160, 60), 1)
    cv2.arrowedLine(img, px(0, 0), px(30, 0), (0, 0, 220), 2, tipLength=0.25)
    cv2.arrowedLine(img, px(0, 0), px(0, 30), (0, 170, 0), 2, tipLength=0.25)
    cv2.putText(img, "x", px(33, 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1)
    cv2.putText(img, "y", px(-8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 170, 0), 1)
    return img


def draw_grid(state, plate_ok):
    """Vue de dessus : grille en mm, plaque, croix pour chaque objet, distance entre eux.
    state[name] = {"p": position mm (3,), "head": direction (2,), "t": instant de la dernière mesure}"""
    global _GRID_BG
    if _GRID_BG is None:
        _GRID_BG = _grid_background()
    img = _GRID_BG.copy()
    px = _grid_px
    H_grid = int((GRID_RANGE_MM[3] - GRID_RANGE_MM[2]) * GRID_SCALE)
    w_mm = (4 * PHANTOM_MARKER_LEN + 3 * PHANTOM_SEP) * 1000
    h_mm = (3 * PHANTOM_MARKER_LEN + 2 * PHANTOM_SEP) * 1000

    now = time.perf_counter()
    visible = {}
    m = GRID_PLATE_MARGIN_MM
    for name, st in state.items():
        if st is None or (now - st["t"]) > GRID_LOST_AFTER_S:
            continue                     # sorti du champ de la caméra : on ne l'affiche plus
        x, y = st["p"][0], st["p"][1]
        if GRID_ONLY_ON_PLATE and not (-m <= x <= w_mm + m and -m <= y <= h_mm + m):
            continue
        color = GRID_COLORS[name]
        cx, cy = px(st["p"][0], st["p"][1])
        r = 12
        cv2.line(img, (cx - r, cy - r), (cx + r, cy + r), color, 3)
        cv2.line(img, (cx - r, cy + r), (cx + r, cy - r), color, 3)
        hx, hy = st["head"]
        cv2.line(img, (cx, cy), (int(cx + 22 * hx), int(cy + 22 * hy)), color, 1)   # orientation
        if st.get("still"):
            cv2.circle(img, (cx, cy), r + 5, color, 1, cv2.LINE_AA)   # cercle = immobile, figé
        label = name + (" (predit)" if st.get("coast") else "") + (" (immobile)" if st.get("still") else "")
        cv2.putText(img, label, (cx + 15, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        visible[name] = st["p"]

    # distance entre les deux objets
    y0 = H_grid + 25
    if "sonde" in visible and "aiguille" in visible:
        a, b = visible["sonde"], visible["aiguille"]
        d2 = float(np.linalg.norm(a[:2] - b[:2]))
        d3 = float(np.linalg.norm(a - b))
        pa, pb = px(a[0], a[1]), px(b[0], b[1])
        cv2.line(img, pa, pb, (90, 90, 90), 1, cv2.LINE_AA)
        mid = ((pa[0] + pb[0]) // 2 + 6, (pa[1] + pb[1]) // 2 - 6)
        cv2.putText(img, f"{d2:.1f} mm", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 2)
        cv2.putText(img, f"Distance sonde-aiguille : {d2:.1f} mm a plat | {d3:.1f} mm en 3D",
                    (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    else:
        cv2.putText(img, "Distance : il faut voir les deux objets", (10, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
    for i, name in enumerate(["sonde", "aiguille"]):
        st = state.get(name) if name in visible else None
        txt = f"{name} : non vu" if st is None else \
            f"{name} : x {st['p'][0]:6.1f}  y {st['p'][1]:6.1f}  hauteur {-st['p'][2]:6.1f} mm"
        cv2.putText(img, txt, (10, y0 + 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    GRID_COLORS[name], 1)
    if not plate_ok:
        cv2.putText(img, "PLAQUE NON DETECTEE : positions figees", (10, H_grid - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    return img


def pivot_calibration(T_list):
    """R_i p_tip + t_i = p_pivot  ->  [R_i  -I] [p_tip; p_pivot] = -t_i (moindres carrés)."""
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in T_list])
    b = np.hstack([-T[:3, 3] for T in T_list])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    residuals = (A @ x - b).reshape(-1, 3)
    rms = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
    return x[:3], x[3:], rms


# ---------------------------------------------------------------------------
# Orientation relative aiguille / sonde
def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def euler_zyx_deg(R):
    """Angles de Tait-Bryan Z-Y-X (lacet, tangage, roulis) -> renvoyés (roulis, tangage, lacet) en degrés.
    Attention : mal définis quand le tangage approche ±90°."""
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    pitch = np.arctan2(-R[2, 0], sy)
    return np.degrees([roll, pitch, yaw])


def relative_orientation(T_s, T_a):
    """T_s, T_a : poses des cubes sonde et aiguille dans un MÊME repère (plaque ou caméra).
    Renvoie la pointe et l'axe de l'aiguille dans le repère image S de la sonde, et les angles."""
    T_Sa = np.linalg.inv(T_probe) @ np.linalg.inv(T_s) @ T_a    # cube aiguille -> repère S
    R = T_Sa[:3, :3]
    roll, pitch, yaw = euler_zyx_deg(R)
    d = _unit(R @ needle_axis)                   # direction de l'aiguille dans S
    tip = apply(T_Sa, p_needle_tip) * 1000       # pointe dans S (mm)
    return {"roulis": float(roll), "tangage": float(pitch), "lacet": float(yaw),
            "angle_3d": float(np.degrees(np.arccos(np.clip(d[2], -1, 1)))),
            # 0 = aiguille dans le plan d'image ; positif vers +yS
            "hors_plan": float(np.degrees(np.arcsin(np.clip(d[1], -1, 1)))),
            # angle dans le plan d'image, compté depuis zS (profondeur) vers xS (latéral)
            "dans_plan": float(np.degrees(np.arctan2(d[0], d[2]))),
            "pointe_plan_mm": float(tip[1]),
            "pointe_S_mm": tip, "axe_S": d}


def phantom_frame():
    """Repère fixe du fantôme F, exprimé dans le repère plaque : e3 = normale vers l'intérieur du
    fantôme (surface palpée si elle est calibrée, sinon plan de la plaque), e1 = x de la plaque
    projeté dans la surface, e2 = e3 x e1. Renvoie (E = [e1 e2 e3], origine, n, d0, référence)."""
    if skin_plane is not None:
        n, d0, ref = skin_plane[:3], float(skin_plane[3]), "peau"
    else:
        n, d0, ref = np.array([0.0, 0.0, -1.0]), 0.0, "plaque"
    e3 = -n
    e1 = _unit(np.array([1.0, 0.0, 0.0]) - e3[0] * e3)
    E = np.column_stack([e1, np.cross(e3, e1), e3])
    return E, -d0 * n, n, d0, ref


def phantom_metrics(T_s_ph, T_a_ph):
    """Orientation de l'aiguille et de la sonde dans le repère fixe du fantôme, profondeur de la
    pointe, point d'entrée et longueur insérée. T_s_ph, T_a_ph : poses des cubes en repère plaque."""
    E, o, n, d0, ref = phantom_frame()
    tip = apply(T_a_ph, p_needle_tip)
    d = _unit(T_a_ph[:3, :3] @ needle_axis)
    dF = E.T @ d
    tipF = E.T @ (tip - o) * 1000
    S = T_s_ph @ T_probe                               # repère S -> plaque
    xF, vS = E.T @ S[:3, 0], S[:3, :3].T @ E[:, 2]     # xS vu du fantôme, verticale vue de la sonde
    sondeF = E.T @ (S[:3, 3] - o) * 1000
    out = {"ref_plan": ref,
           # angle aiguille / surface : 90 = perpendiculaire, + = la pointe s'enfonce
           "aig_inclinaison_deg": float(np.degrees(np.arcsin(np.clip(dF[2], -1, 1)))),
           "aig_azimut_deg": float(np.degrees(np.arctan2(dF[1], dF[0]))),   # direction dans la surface
           "pointe_F_mm": tipF, "axe_F": dF,
           "sonde_inclinaison_deg": float(np.degrees(np.arccos(np.clip(vS[2], -1, 1)))),
           # bascule dans le plan d'image (autour de yS) et hors plan (autour de xS)
           "sonde_bascule_dans_plan_deg": float(np.degrees(np.arctan2(vS[0], vS[2]))),
           "sonde_bascule_hors_plan_deg": float(np.degrees(np.arctan2(vS[1], vS[2]))),
           "sonde_rotation_deg": float(np.degrees(np.arctan2(xF[1], xF[0]))),  # orientation de xS
           "sonde_F_mm": sondeF}
    if ref == "peau":
        out["profondeur_mm"] = float(tipF[2])            # > 0 : pointe sous la surface
        out["sonde_ecart_mm"] = float(-sondeF[2])        # > 0 : face de la sonde au-dessus de la peau
        den = n @ d
        if abs(den) > 1e-3:
            entry = tip - (n @ tip + d0) / den * d
            out["entree_F_mm"] = E.T @ (entry - o) * 1000
            out["entree_S_mm"] = apply(np.linalg.inv(S), entry) * 1000
            out["longueur_inseree_mm"] = float(np.linalg.norm(tip - entry) * 1000 * np.sign(tipF[2]))
    return out


def rot_to_quat(R):
    """Matrice de rotation -> quaternion unitaire (w, x, y, z)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(1 + tr)
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# Colonnes communes à orientation_*.csv (temps réel) et lisse_*.csv (hors ligne) :
# (nom de colonne, clé dans le dictionnaire de mesures, indice si vecteur)
METRIC_COLUMNS = [
    ("roulis_deg", "roulis", None), ("tangage_deg", "tangage", None), ("lacet_deg", "lacet", None),
    ("angle_3d_deg", "angle_3d", None), ("hors_plan_deg", "hors_plan", None),
    ("dans_plan_deg", "dans_plan", None),
    ("pointe_xS_mm", "pointe_S_mm", 0), ("pointe_yS_mm", "pointe_S_mm", 1),
    ("pointe_zS_mm", "pointe_S_mm", 2),
    ("axe_xS", "axe_S", 0), ("axe_yS", "axe_S", 1), ("axe_zS", "axe_S", 2),
    ("ref_plan", "ref_plan", None),
    ("aig_inclinaison_deg", "aig_inclinaison_deg", None), ("aig_azimut_deg", "aig_azimut_deg", None),
    ("pointe_xF_mm", "pointe_F_mm", 0), ("pointe_yF_mm", "pointe_F_mm", 1),
    ("pointe_zF_mm", "pointe_F_mm", 2),
    ("profondeur_mm", "profondeur_mm", None), ("longueur_inseree_mm", "longueur_inseree_mm", None),
    ("entree_xF_mm", "entree_F_mm", 0), ("entree_yF_mm", "entree_F_mm", 1),
    ("entree_xS_mm", "entree_S_mm", 0), ("entree_yS_mm", "entree_S_mm", 1),
    ("entree_zS_mm", "entree_S_mm", 2),
    ("sonde_inclinaison_deg", "sonde_inclinaison_deg", None),
    ("sonde_bascule_dans_plan_deg", "sonde_bascule_dans_plan_deg", None),
    ("sonde_bascule_hors_plan_deg", "sonde_bascule_hors_plan_deg", None),
    ("sonde_rotation_deg", "sonde_rotation_deg", None), ("sonde_ecart_mm", "sonde_ecart_mm", None),
]


def metric_values(o):
    out = []
    for _, key, i in METRIC_COLUMNS:
        v = o.get(key)
        out.append(None if v is None else (float(v[i]) if i is not None else v))
    return out


def fmt_csv(v, digits=3):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.{digits}f}".replace(".", ",")
    return str(v)


def calib_code():
    return "-".join(f"{k}{int(v)}" for k, v in calib_state.items())


def fit_plane(pts):
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c)[2][-1]
    return n, c, float(np.sqrt(np.mean(((pts - c) @ n) ** 2)))


def probe_frame_from_points(pts):
    """pts (N>=3, 3) en repère du support sonde (m) : pts[0] et pts[1] = milieux des petits côtés de la
    face du transducteur (côté encoche puis côté opposé), les suivants = autres points de la face
    (de préférence les 4 coins : la face est étroite, ils fixent l'inclinaison du plan).
    Renvoie (T repère S -> cube, rms plan (m), longueur pts0-pts1 (m))."""
    n, c, rms = fit_plane(pts)
    if n @ c < 0:                        # zS s'éloigne du cube, vers le patient
        n = -n
    x = pts[1] - pts[0]
    x = _unit(x - (x @ n) * n)
    o = (pts[0] + pts[1]) / 2
    o = o - ((o - c) @ n) * n            # origine ramenée sur le plan de la face
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(n, x), n])
    T[:3, 3] = o
    return T, rms, float(np.linalg.norm(pts[1] - pts[0]))


def skin_plane_from_points(pts):
    n, c, rms = fit_plane(pts)
    if n[2] > 0:                         # repère plaque : z vers la table, l'extérieur est vers -z
        n = -n
    return np.r_[n, -n @ c], rms


def spin_calibration(R_list, tip):
    """Aiguille tournée sur elle-même dans un guide fixe : son axe a (repère cube) reste aligné
    sur une direction fixe w (repère plaque) : R_i a = w  ->  [R_i  -I][a; w] = 0 (SVD).
    Renvoie (axe, résidu rms en degrés, rotation balayée en degrés, distance centre cube / axe)."""
    A = np.vstack([np.hstack([R, -np.eye(3)]) for R in R_list])
    x = np.linalg.svd(A)[2][-1]
    a, w = _unit(x[:3]), _unit(x[3:])
    if a @ tip < 0:                      # orienté vers la pointe
        a, w = -a, -w
    res = [np.degrees(np.arccos(np.clip((R @ a) @ w, -1, 1))) for R in R_list]
    spread = max(rot_angle_deg(R_list[0], R) for R in R_list)
    offset = float(np.linalg.norm(np.cross(tip, a)))
    return a, float(np.sqrt(np.mean(np.square(res)))), spread, offset


def _calib_file(key):
    return os.path.join(OUTPUT_DIR, CALIB_FILES[key])


def calib_summary():
    return " | ".join(f"{k} {'OK' if v else '--'}" for k, v in calib_state.items())


def load_calibrations():
    global p_needle_tip, needle_axis, T_probe, skin_plane
    for key in CALIB_FILES:
        path = _calib_file(key)
        if not os.path.exists(path):
            continue
        data = np.load(path)
        forme = str(data["forme"]) if "forme" in data.files else "cube"
        if key != "peau" and forme != TOOL_SHAPE:     # la surface du fantôme ne dépend pas du support
            print(f"  {CALIB_FILES[key]} ignoré : calibration faite avec le support '{forme}', "
                  f"pas '{TOOL_SHAPE}'. À refaire.")
            continue
        if key == "pivot":
            p_needle_tip = data["tip"]
        elif key == "axe":
            needle_axis = data["axis"]
        elif key == "sonde":
            T_probe = data["T"]
        else:
            skin_plane = data["plane"]
        calib_state[key] = True
    print("Calibrations : " + calib_summary() + "   (-- = valeur par défaut / absente)")


def _nice_step(span, steps):
    for s in steps:
        if span / s <= 6:
            return s
    return steps[-1]


class OrientationPlot:
    """Courbes glissantes de l'orientation relative (ORIENT_HISTORY_S dernières secondes)."""
    ANGLES = (("hors_plan", "hors plan (sonde)", (0, 0, 220)),
              ("dans_plan", "dans plan (sonde)", (0, 150, 0)),
              ("aig_inclinaison_deg", "aiguille / peau", (200, 120, 0)))
    DIST = (("profondeur_mm", "profondeur sous la peau", (160, 60, 160)),
            ("pointe_plan_mm", "pointe -> plan d'image", (0, 140, 255)))

    def __init__(self):
        self.hist = deque()

    def add(self, t, o, src=""):
        self.hist.append((t, o, src))
        while self.hist and t - self.hist[0][0] > ORIENT_HISTORY_S:
            self.hist.popleft()

    def _panel(self, img, rect, series, now, unit, min_span, steps):
        x0, y0, x1, y1 = rect
        cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), 1)
        vals = [o[k] for _, o, _ in self.hist if o is not None for k, _, _ in series
                if o.get(k) is not None]
        if vals:
            lo, hi = min(vals), max(vals)
        else:
            lo, hi = -min_span / 2, min_span / 2
        if hi - lo < min_span:
            c = (hi + lo) / 2
            lo, hi = c - min_span / 2, c + min_span / 2
        pad = 0.1 * (hi - lo)
        lo, hi = lo - pad, hi + pad

        def py(v):
            return int(round(y1 - (v - lo) / (hi - lo) * (y1 - y0)))

        def pxt(t):
            return int(round(x0 + (t - (now - ORIENT_HISTORY_S)) / ORIENT_HISTORY_S * (x1 - x0)))

        step = _nice_step(hi - lo, steps)
        v = np.ceil(lo / step) * step
        while v <= hi:
            cv2.line(img, (x0, py(v)), (x1, py(v)), (150, 150, 150) if abs(v) < 1e-9 else (230, 230, 230), 1)
            cv2.putText(img, f"{0.0 if abs(v) < 1e-9 else v:g}", (4, py(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
            v += step
        for s in range(int(ORIENT_HISTORY_S) + 1):     # graduation temps : une par seconde
            xt = pxt(now - s)
            cv2.line(img, (xt, y1), (xt, y1 + 4), (120, 120, 120), 1)
            if s % 2 == 0:
                cv2.putText(img, f"-{s}s", (xt - 12, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (110, 110, 110), 1)
        cv2.putText(img, unit, (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
        for i, (key, label, color) in enumerate(series):
            prev = None
            for t, o, _ in self.hist:
                if o is None or o.get(key) is None:
                    prev = None
                    continue
                pt = (pxt(t), py(o[key]))
                if prev is not None and t - prev[0] <= ORIENT_GAP_S:
                    cv2.line(img, prev[1], pt, color, 2, cv2.LINE_AA)
                prev = (t, pt)
            cv2.putText(img, label, (x1 - 230, y0 + 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    def draw(self, now, recording=False):
        W, H = ORIENT_PLOT_SIZE
        img = np.full((H, W, 3), 255, np.uint8)
        last = next(((o, s) for _, o, s in reversed(self.hist) if o is not None), None)
        fresh = bool(self.hist) and self.hist[-1][1] is not None
        if last and fresh:
            o, src = last
            l1 = (f"hors plan {o['hors_plan']:+6.1f} deg | dans plan {o['dans_plan']:+6.1f} deg"
                  f" | angle 3D {o['angle_3d']:6.1f} deg   [{src}]")
            l2 = (f"aiguille/peau {o['aig_inclinaison_deg']:5.1f} deg | sonde inclinee "
                  f"{o['sonde_inclinaison_deg']:4.1f} deg" if "aig_inclinaison_deg" in o
                  else f"roulis {o['roulis']:+6.1f} | tangage {o['tangage']:+6.1f} | lacet {o['lacet']:+6.1f}")
            if "profondeur_mm" in o:
                l2 += f" | profondeur {o['profondeur_mm']:+6.1f} mm"
            cv2.putText(img, l1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(img, l2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
        else:
            cv2.putText(img, "Orientation : il faut voir les deux cubes", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 120, 120), 2)
        if recording:
            cv2.circle(img, (W - 20, 20), 8, (0, 0, 230), -1)
            cv2.putText(img, "REC", (W - 70, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 230), 2)
        top, bottom_gap, mid = 70, 28, int(70 + (H - 70) * 0.62)
        self._panel(img, (45, top, W - 10, mid - bottom_gap), self.ANGLES, now, "deg", 20.0,
                    (1, 2, 5, 10, 15, 30, 45, 90))
        self._panel(img, (45, mid, W - 10, H - bottom_gap), self.DIST, now, "mm", 10.0,
                    (0.5, 1, 2, 5, 10, 20, 50, 100))
        return img


class OrientationLog:
    """Enregistrement (séparateur ';', virgule décimale : compatible Excel FR) :
    - orientation_<date>.csv : grandeurs calculées en temps réel (filtrées) ;
    - poses_<date>.csv       : poses BRUTES des cubes en repère plaque + covariance de position,
                               pour le lissage hors ligne (lissage_trajectoire.py) ;
    - poses_<date>_calib.npz : calibrations utilisées pendant l'enregistrement."""
    FIELDS = ["t_s", "source"] + [c[0] for c in METRIC_COLUMNS] + ["calibrations"]
    POSE_FIELDS = ["t_s", "instrument", "x_mm", "y_mm", "z_mm", "qw", "qx", "qy", "qz",
                   "cxx_mm2", "cxy_mm2", "cxz_mm2", "cyy_mm2", "cyz_mm2", "czz_mm2",
                   "n_faces", "err_px", "plaque"]

    def __init__(self):
        self.f, self.w, self.fp, self.wp = None, None, None, None
        self.t0, self.path, self.n = 0.0, "", 0

    @property
    def active(self):
        return self.f is not None

    def start(self, t):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(OUTPUT_DIR, f"orientation_{stamp}.csv")
        self.pose_path = os.path.join(OUTPUT_DIR, f"poses_{stamp}.csv")
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f, delimiter=";")
        self.w.writerow(self.FIELDS)
        self.fp = open(self.pose_path, "w", newline="", encoding="utf-8")
        self.wp = csv.writer(self.fp, delimiter=";")
        self.wp.writerow(self.POSE_FIELDS)
        np.savez(os.path.join(OUTPUT_DIR, f"poses_{stamp}_calib.npz"), tip=p_needle_tip,
                 axis=needle_axis, T_probe=T_probe,
                 skin_plane=skin_plane if skin_plane is not None else np.zeros(0),
                 state=np.array([calib_state[k] for k in CALIB_FILES]))
        self.t0, self.n = t, 0
        print(f"Enregistrement : {self.path}\n               + {self.pose_path} (poses brutes)")

    def write(self, t, o, src):
        if not self.active or o is None:
            return
        self.w.writerow([fmt_csv(t - self.t0), src] + [fmt_csv(v) for v in metric_values(o)]
                        + [calib_code()])
        self.n += 1

    def write_pose(self, t, name, T_rel, cov_mm2, n_faces, err_px, plate):
        if not self.active:
            return
        p, q = T_rel[:3, 3] * 1000, rot_to_quat(T_rel[:3, :3])
        c = [cov_mm2[0, 0], cov_mm2[0, 1], cov_mm2[0, 2], cov_mm2[1, 1], cov_mm2[1, 2], cov_mm2[2, 2]]
        self.wp.writerow([fmt_csv(t - self.t0, 4), name] + [fmt_csv(v, 4) for v in p]
                         + [fmt_csv(v, 7) for v in q] + [fmt_csv(v, 5) for v in c]
                         + [int(n_faces), fmt_csv(float(err_px)), plate])

    def stop(self):
        if self.active:
            self.f.close()
            self.fp.close()
            print(f"Enregistrement terminé : {self.n} lignes. Lissage : "
                  f"python lissage_trajectoire.py {os.path.basename(self.pose_path)}")
        self.f, self.w, self.fp, self.wp = None, None, None, None


# ---------------------------------------------------------------------------
def calibrate(cam_id, out):
    board = cv2.aruco.CharucoBoard(CHARUCO_SQUARES, CHARUCO_SQUARE_LEN, CHARUCO_MARKER_LEN, DICT)
    detector = cv2.aruco.CharucoDetector(board)
    cap = open_camera(cam_id)
    all_obj, all_img, size = [], [], None
    print("ESPACE: capturer | C: calibrer | Q: quitter")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
        vis = frame.copy()
        if ch_ids is not None and len(ch_ids) > 0:
            # Formats différents entre OpenCV 4 et 5 : on normalise avant de dessiner
            ch_corners = np.asarray(ch_corners, dtype=np.float32).reshape(-1, 1, 2)
            ch_ids = np.asarray(ch_ids, dtype=np.int32).reshape(-1, 1)
            cv2.aruco.drawDetectedCornersCharuco(vis, ch_corners, ch_ids)
        cv2.putText(vis, f"vues: {len(all_obj)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("calibration", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            n = 0 if ch_ids is None else len(ch_ids)
            if n >= 8:
                obj, img = board.matchImagePoints(ch_corners, ch_ids)
                all_obj.append(np.asarray(obj, dtype=np.float32).reshape(-1, 1, 3))
                all_img.append(np.asarray(img, dtype=np.float32).reshape(-1, 1, 2))
                print(f"Vue {len(all_obj)} capturée ({n} coins détectés)")
            else:
                print(f"Vue refusée : seulement {n} coins détectés (il en faut au moins 8)")
        elif k == ord("c"):
            if len(all_obj) < 15:
                print(f"Pas assez de vues : {len(all_obj)} capturées, il en faut au moins 15")
                continue
            print("Calcul de la calibration en cours...")
            rms, K, dist, _, _ = cv2.calibrateCamera(all_obj, all_img, size, None, None)
            print(f"Erreur de reprojection RMS : {rms:.3f} px (viser < 0.5 px)")
            np.savez(out, K=K, dist=dist, size=size)
            print(f"Calibration sauvegardée dans {os.path.abspath(out)}")
            break
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Géométrie réelle des dodécaèdres (mode geometrie)
GEOM_MIN_VIEWS = 10          # vues de face nécessaires pour mesurer un marqueur
GEOM_AUTO_FRAMES = 80        # calcul automatique dès N images gardées et toutes les faces assez vues...
GEOM_MAX_FRAMES = 800        # ... ou dans tous les cas à N images (faces jamais vues : modèle théorique)
GEOM_NEW_VIEW_DEG = 4.0      # une image n'est gardée que si l'objet a tourné d'au moins N degrés
GEOM_RELAXED_ERR_PX = 10.0   # tolérance de reprojection pendant la mesure (le modèle théorique peut être faux)
GEOM_FACING_COS = 0.5        # un marqueur n'est mesuré que s'il est vu à moins de 60° de face
GEOM_ITERS = 25              # tours au plus (arrêt dès que l'erreur ne baisse plus)


def kabsch_align(P, Q):
    """Déplace le nuage P (N,3) pour qu'il se superpose au mieux à Q (rotation + translation)."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (P - pc) @ R.T + qc


def _face_normal(quad):
    u, v = quad[1] - quad[0], quad[0] - quad[3]
    return _unit(np.cross(u, v))


def _refine_face(F, views, sq, K, dist, iters=6):
    """Pose F (repère marqueur -> repère support) qui minimise l'erreur de reprojection des 4 coins
    du marqueur sur toutes les vues où il est vu (Gauss-Newton, jacobienne numérique).
    views : liste de (T_j support -> caméra, coins image (4,2))."""
    img = np.concatenate([v[1] for v in views])

    def proj(G):
        out = []
        for T, _ in views:
            M = T @ G
            p, _ = cv2.projectPoints(sq, cv2.Rodrigues(M[:3, :3])[0], M[:3, 3], K, dist)
            out.append(p.reshape(4, 2))
        return np.concatenate(out)

    for _ in range(iters):
        r = (img - proj(F)).ravel()
        J = np.empty((r.size, 6))
        for i in range(6):
            d = np.zeros(6)
            d[i] = 1e-6
            J[:, i] = (proj(F @ to_T(d[:3], d[3:])) - proj(F)).ravel() / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(6), J.T @ r)
        F = F @ to_T(step[:3], step[3:])
        if np.linalg.norm(step[:3]) < 1e-7 and np.linalg.norm(step[3:]) < 1e-8:
            break
    return F


def solve_tool_geometry(frames, first_id, K, dist, iters=GEOM_ITERS, verbose=True):
    """Ajustement de faisceaux par blocs. frames : liste de (corners, ids) où le support est vu avec
    au moins 2 faces. On alterne : (1) pose du support dans chaque image avec le modèle courant ;
    (2) pose de chaque marqueur dans le repère du support, qui minimise l'erreur de reprojection
    sur TOUTES les images où il est vu de face. Après chaque tour, le modèle est recalé sur le modèle
    théorique (même repère : les calibrations pivot / axe / sonde restent proches).
    Renvoie (modèle (N,4,3), vues par face, erreur de reprojection médiane avant, après)."""
    global MAX_REPROJ_ERR_PX
    saved_err, MAX_REPROJ_ERR_PX = MAX_REPROJ_ERR_PX, GEOM_RELAXED_ERR_PX
    try:
        return _solve_tool_geometry(frames, first_id, K, dist, iters, verbose)
    finally:
        MAX_REPROJ_ERR_PX = saved_err


def _solve_tool_geometry(frames, first_id, K, dist, iters, verbose):
    nominal = nominal_tool_obj()
    model = nominal.copy()
    m = TOOL_MARKER_LEN / 2
    sq = np.array([[-m, m, 0], [m, m, 0], [m, -m, 0], [-m, -m, 0]], np.float64)
    nf = len(model)
    err_hist, counts = [], np.zeros(nf, int)

    def face_T(q):                       # repère marqueur (centre, u, v, n) -> repère support
        u = _unit(q[1] - q[0])
        n = _face_normal(q)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.column_stack([u, np.cross(n, u), n]), q.mean(axis=0)
        return T

    for it in range(iters + 1):
        board = tool_board(first_id, model)
        views = {k: [] for k in range(nf)}
        errs = []
        for corners, ids in frames:
            res, _ = estimate_pose(board, corners, ids, K, dist)
            if res is None or res[3] < 2:
                continue
            errs.append(res[2])
            T = to_T(res[0], res[1])
            for c, i in zip(corners, np.asarray(ids).ravel()):
                k = int(i) - first_id
                if not 0 <= k < nf:
                    continue
                n = T[:3, :3] @ _face_normal(model[k])
                ctr = T[:3, :3] @ model[k].mean(axis=0) + T[:3, 3]
                if n @ -_unit(ctr) < GEOM_FACING_COS:
                    continue
                views[k].append((T, np.asarray(c, np.float64).reshape(4, 2)))
        err_hist.append(float(np.median(errs)) if errs else np.nan)
        if verbose:
            print(f"  tour {it} : erreur de reprojection médiane {err_hist[-1]:.3f} px")
        if it == iters or (it >= 3 and err_hist[-2] - err_hist[-1] < 0.002):
            break
        counts = np.array([len(views[k]) for k in range(nf)])
        new = model.copy()
        for k in range(nf):
            if counts[k] >= GEOM_MIN_VIEWS:
                F = _refine_face(face_T(model[k]), views[k], sq, K, dist)
                new[k] = sq @ F[:3, :3].T + F[:3, 3]
        model = kabsch_align(new.reshape(-1, 3), nominal.reshape(-1, 3)).reshape(model.shape)
    return model, counts, err_hist[0], err_hist[-1]


def geometry_report(model):
    nominal = nominal_tool_obj()
    rows = []
    for k, (q, q0) in enumerate(zip(model, nominal)):
        d_mm = np.linalg.norm(q.mean(axis=0) - q0.mean(axis=0)) * 1000
        d_deg = np.degrees(np.arccos(np.clip(_face_normal(q) @ _face_normal(q0), -1, 1)))
        u, u0 = q[1] - q[0], q0[1] - q0[0]
        rows.append((k, d_mm, d_deg, np.degrees(np.arctan2(np.cross(u0, u) @ _face_normal(q0), u0 @ u))))
    return rows


def _finish_geometry(name, first, frames, K, dist):
    """Calcule, affiche et enregistre la géométrie d'un support. Renvoie True si enregistrée."""
    print(f"\n=== Géométrie {name} : calcul sur {len(frames)} images ===")
    model, counts, e0, e1 = solve_tool_geometry(frames, first, K, dist)
    print(f"Erreur de reprojection médiane : {e0:.3f} px (modèle théorique) -> {e1:.3f} px (mesuré)")
    for (f, d_mm, d_deg, rot), n in zip(geometry_report(model), counts):
        flag = "" if n >= GEOM_MIN_VIEWS else "   (pas assez vu : position théorique gardée)"
        warn = "   <- GROS écart : autocollant décollé, tourné ou sur la mauvaise face ?" \
            if (d_mm > 1.5 or d_deg > 5 or abs(rot) > 5) and n >= GEOM_MIN_VIEWS else ""
        print(f"  {TOOL_FACE_NAMES[f]:>3} : décalage {d_mm:4.2f} mm | inclinaison {d_deg:4.2f} deg |"
              f" rotation {rot:+5.2f} deg | {n:4d} vues{flag}{warn}")
    if not e1 < e0:
        print("Pas d'amélioration : rien n'est enregistré (images floues ? montre plus d'angles).")
        return False
    path = os.path.join(OUTPUT_DIR, GEOM_FILES[first])
    np.savez(path, obj=model, forme=TOOL_SHAPE, edge=TOOL_EDGE, marker=TOOL_MARKER_LEN,
             counts=counts, err_before=e0, err_after=e1)
    print(f"Géométrie {name} sauvegardée dans {path}")
    print("  -> à refaire ensuite dans le suivi : " + ("pivot (P) et axe (A)." if name == "aiguille"
                                                       else "repère sonde (1/2)."))
    return True


def geometry_mode(cam_id, calib_path, objets=("sonde", "aiguille")):
    """Mesure la géométrie réelle des dodécaèdres présents dans le champ, sans rien régler :
    toute image où au moins 2 faces d'un support sont détectées (et où il a un peu tourné) est
    gardée ; le calcul se lance tout seul. C = calculer tout de suite, Q = quitter."""
    data = np.load(calib_path)
    K, dist = data["K"], data["dist"]
    n_faces = len(tool_faces())
    firsts = {"sonde": PROBE_IDS_START, "aiguille": NEEDLE_IDS_START}
    obj = {n: {"first": firsts[n], "frames": [], "seen": np.zeros(n_faces, int), "R": None,
               "board": tool_board(firsts[n], nominal_tool_obj()), "done": False, "now": 0,
               "why": "aucun marqueur de cet objet vu"}
           for n in objets}
    msg, msg_t = "", 0.0                          # message affiché quelques secondes dans la fenêtre
    others = {n: f for n, f in firsts.items() if n not in objets}
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    detector = cv2.aruco.ArucoDetector(DICT, params)
    cap = open_camera(cam_id)
    print("Géométrie des dodécaèdres : tourne LENTEMENT chaque dodécaèdre devant la caméra (un à la fois"
          " ou les deux), pour montrer toutes ses faces. Le calcul se lance tout seul.\n"
          "C = calculer maintenant avec ce qui a été vu | Q = quitter\n"
          "IMPORTANT : clique d'abord sur la fenêtre vidéo, sinon les touches ne sont pas reçues.")
    global MAX_REPROJ_ERR_PX
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        vis = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        flat = [] if ids is None else [int(i) for i in np.asarray(ids).ravel()]
        for name, o in obj.items():
            mine = [k - o["first"] for k in flat if 0 <= k - o["first"] < n_faces]
            o["now"] = len(mine)
            if o["done"]:
                continue
            if len(mine) < 2:
                o["why"] = ("aucun marqueur de cet objet vu" if not mine else
                            "1 seule face vue : incline l'objet pour en montrer 2 ou plus")
                continue
            saved, MAX_REPROJ_ERR_PX = MAX_REPROJ_ERR_PX, GEOM_RELAXED_ERR_PX
            res, why = estimate_pose(o["board"], corners, ids, K, dist)
            MAX_REPROJ_ERR_PX = saved
            if res is None:
                o["why"] = f"pose impossible ({why}) : calib.npz fait avec une AUTRE camera ?"
                continue
            R = cv2.Rodrigues(res[0])[0]
            if o["R"] is not None and rot_angle_deg(o["R"], R) < GEOM_NEW_VIEW_DEG:
                o["why"] = "tourne l'objet (vue trop proche de la precedente)"
                continue                         # vue trop proche de la précédente
            o["why"] = "image gardee"
            o["R"] = R
            o["frames"].append((tuple(np.array(c, np.float32) for c in corners), np.array(ids).copy()))
            T = to_T(res[0], res[1])             # une face ne compte que si elle est vue de face
            for k in mine:
                q = nominal_tool_obj()[k]
                ctr = T[:3, :3] @ q.mean(axis=0) + T[:3, 3]
                if (T[:3, :3] @ _face_normal(q)) @ -_unit(ctr) >= GEOM_FACING_COS:
                    o["seen"][k] += 1
            enough = (o["seen"] >= GEOM_MIN_VIEWS).all()
            if (len(o["frames"]) >= GEOM_AUTO_FRAMES and enough) or len(o["frames"]) >= GEOM_MAX_FRAMES:
                o["done"] = _finish_geometry(name, o["first"], o["frames"], K, dist) or "echec"
        y = 30
        txt = "marqueurs vus : " + (", ".join(str(i) for i in sorted(flat)) if flat else "aucun")
        for oname, f in others.items():
            if any(0 <= i - f < n_faces for i in flat):
                txt += f"  <- ce sont ceux de la {oname.upper()} : relance avec l'objet {oname}"
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y += 34
        for name, o in obj.items():
            if o["done"]:
                txt, col = f"{name} : TERMINE" + (" (echec, voir console)" if o["done"] == "echec" else ""), (0, 200, 0)
            else:
                txt = (f"{name} : {o['now']} faces vues | {len(o['frames'])} images gardees"
                       f" (calcul auto a {GEOM_AUTO_FRAMES} si toutes les faces sont vertes, sinon {GEOM_MAX_FRAMES})")
                col = (255, 255, 255)
            cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
            if not o["done"]:
                for k in range(n_faces):
                    c = (0, 200, 0) if o["seen"][k] >= GEOM_MIN_VIEWS else (0, 0, 230)
                    cv2.putText(vis, f"{TOOL_FACE_NAMES[k]}:{o['seen'][k]}", (10 + 80 * k, y + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
                cv2.putText(vis, o["why"], (10, y + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(vis, o["why"], (10, y + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            y += 95
        if msg and time.perf_counter() - msg_t < 4.0:
            h = vis.shape[0]
            cv2.putText(vis, msg, (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5)
            cv2.putText(vis, msg, (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        cv2.imshow("geometrie", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("c"), ord("C")):
            for name, o in obj.items():
                if not o["done"] and len(o["frames"]) >= 20:
                    msg, msg_t = f"Calcul {name} en cours (voir le Terminal)...", time.perf_counter()
                    cv2.putText(vis, msg, (10, vis.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                    cv2.imshow("geometrie", vis)
                    cv2.waitKey(1)
                    o["done"] = _finish_geometry(name, o["first"], o["frames"], K, dist) or "echec"
                elif not o["done"]:
                    msg = (f"C : seulement {len(o['frames'])} images gardees pour {name}, il en faut 20"
                           f" -> {o['why']}")
                    msg_t = time.perf_counter()
                    print(msg)
        if key in (ord("q"), ord("Q")) or all(o["done"] for o in obj.values()):
            break
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Optimisations
def rot_angle_deg(R1, R2):
    c = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def orthonormalize(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


class Kalman3D:
    """Position + vitesse (modèle à vitesse constante), en mm, pas de temps variable."""

    def __init__(self, p, t):
        self.x = np.r_[p, 0.0, 0.0, 0.0].astype(float)
        self.P = np.diag([KALMAN_MEAS_STD ** 2] * 3 + [500.0 ** 2] * 3)
        self.t = t

    def predict(self, t):
        dt = max(t - self.t, 1e-4)
        self.t = t
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        I3 = np.eye(3)
        Q = KALMAN_ACCEL_STD ** 2 * np.block([[0.25 * dt ** 4 * I3, 0.5 * dt ** 3 * I3],
                                               [0.5 * dt ** 3 * I3, dt ** 2 * I3]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3]

    def update(self, z):
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + KALMAN_MEAS_STD ** 2 * np.eye(3)
        G = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + G @ (z - H @ self.x)
        self.P = (np.eye(6) - G @ H) @ self.P
        return self.x[:3]


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class PoseFilter:
    """Filtre One Euro sur une pose complète (position en mm + orientation).
    Lissage fort quand l'objet est immobile, faible quand il bouge vite : supprime les
    micro-vibrations sans ajouter de retard pendant les gestes."""

    def __init__(self, T, t):
        self.R = T[:3, :3].copy()
        self.p = T[:3, 3] * 1000.0
        self.v = np.zeros(3)              # vitesse filtrée (mm/s), sert aussi à la prédiction
        self.w = 0.0                      # vitesse angulaire filtrée (deg/s)
        self.t = t

    def update(self, T, t):
        dt = max(t - self.t, 1e-4)
        self.t = t
        # position
        p = T[:3, 3] * 1000.0
        a_d = _alpha(1.0, dt)
        self.v = a_d * (p - self.p) / dt + (1 - a_d) * self.v
        a = _alpha(ONEEURO_MIN_CUTOFF + ONEEURO_BETA * np.linalg.norm(self.v), dt)
        self.p = self.p + a * (p - self.p)
        # orientation : on avance d'une fraction de la rotation qui reste à faire
        delta = cv2.Rodrigues(self.R.T @ T[:3, :3])[0].ravel()
        self.w = a_d * np.degrees(np.linalg.norm(delta)) / dt + (1 - a_d) * self.w
        a_r = _alpha(ONEEURO_MIN_CUTOFF_ROT + ONEEURO_BETA_ROT * self.w, dt)
        self.R = orthonormalize(self.R @ cv2.Rodrigues(a_r * delta)[0])
        return self.pose()

    def predict(self, t):
        T = self.pose()
        T[:3, 3] += self.v * (t - self.t) / 1000.0
        return T

    def pose(self):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p / 1000.0
        return T


class SmoothFilter:
    """Filtre "lisse" : Kalman position/vitesse dont le bruit de mesure dépend de la qualité
    de chaque mesure. Une caméra seule mesure bien les déplacements latéraux mais mal la
    profondeur : le filtre le sait et lisse surtout dans l'axe caméra–objet. Les mesures
    aberrantes (saut d'une image) sont ignorées. L'orientation est lissée à part."""

    def __init__(self, T, t):
        self.x = np.r_[T[:3, 3] * 1000.0, 0.0, 0.0, 0.0]
        self.P = np.diag([4.0] * 3 + [200.0 ** 2] * 3)
        self.t, self.R, self.w, self.outliers = t, T[:3, :3].copy(), 0.0, 0

    def predict(self, t):
        dt = max(t - self.t, 1e-4)
        self.t = t
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        I3 = np.eye(3)
        Q = SMOOTH_ACCEL_STD ** 2 * np.block([[0.25 * dt ** 4 * I3, 0.5 * dt ** 3 * I3],
                                              [0.5 * dt ** 3 * I3, dt ** 2 * I3]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return dt

    def update(self, T, cov, t):
        """T : pose mesurée (repère plaque) ; cov : covariance de la position mesurée (mm²)."""
        dt = self.predict(t)
        z = T[:3, 3] * 1000.0
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + cov
        y = z - self.x[:3]
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > SMOOTH_GATE ** 2:
            self.outliers += 1
            if self.outliers < SMOOTH_GATE_RESET:
                return self.pose()                # saut isolé : on garde la prédiction
            self.__init__(T, t)                   # le saut persiste : vrai déplacement
            return self.pose()
        self.outliers = 0
        G = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + G @ y
        self.P = (np.eye(6) - G @ H) @ self.P
        # orientation (One Euro sur la rotation)
        delta = cv2.Rodrigues(self.R.T @ T[:3, :3])[0].ravel()
        a_d = _alpha(1.0, dt)
        self.w = a_d * np.degrees(np.linalg.norm(delta)) / dt + (1 - a_d) * self.w
        a_r = _alpha(SMOOTH_ROT_MIN_CUTOFF + SMOOTH_ROT_BETA * self.w, dt)
        self.R = orthonormalize(self.R @ cv2.Rodrigues(a_r * delta)[0])
        return self.pose()

    def predict_pose(self, t):
        T = self.pose()
        T[:3, 3] += self.x[3:] * (t - self.t) / 1000.0
        return T

    def pose(self):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.x[:3] / 1000.0
        return T


def measurement_cov(T_cam_obj, quality, K, R_ph_cam):
    """Covariance (mm², repère plaque) de la position mesurée d'un objet.
    Latéral : sigma = bruit_px * distance / focale. Profondeur : beaucoup plus grande,
    d'autant plus que la zone de marqueurs vue est petite."""
    err_px, n_used, spread_m = quality
    t = T_cam_obj[:3, 3]
    dist_mm = np.linalg.norm(t) * 1000.0
    s_px = max(err_px, SMOOTH_PX_NOISE)
    s_lat = s_px * dist_mm / K[0, 0]
    s_dep = s_lat * dist_mm / max(spread_m * 1000.0, 10.0)
    if n_used == 1:
        s_lat, s_dep = s_lat * SMOOTH_ONE_FACE_PENALTY, s_dep * SMOOTH_ONE_FACE_PENALTY
    u = t / np.linalg.norm(t)                    # axe caméra -> objet
    cov_cam = s_lat ** 2 * np.eye(3) + (s_dep ** 2 - s_lat ** 2) * np.outer(u, u)
    return SMOOTH_MEAS_GAIN ** 2 * (R_ph_cam @ cov_cam @ R_ph_cam.T)


class PlateLock:
    """Moyenne la pose de la plaque, puis la fige ; recommence si la plaque a bougé."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples, self.T, self.n, self.bad = [], None, 0, 0

    def update(self, T_meas):
        if T_meas is None:
            return
        if self.T is None:                       # phase d'apprentissage
            self.samples.append(T_meas)
            if len(self.samples) >= PLATE_LOCK_FRAMES:
                # médiane des positions, puis on écarte les poses à plus de 2 mm (image floue, reflet)
                pos = np.array([T[:3, 3] for T in self.samples])
                med = np.median(pos, axis=0)
                good = [T for T, q in zip(self.samples, pos) if np.linalg.norm(q - med) * 1000 < 2.0]
                if len(good) < PLATE_LOCK_FRAMES // 2:
                    print("Plaque : mesures trop dispersées, nouvel essai (caméra fixe ? plaque bien visible ?)")
                    self.samples = []
                    return
                R = orthonormalize(sum(T[:3, :3] for T in good))
                t = np.mean([T[:3, 3] for T in good], axis=0)
                spread = float(np.std(pos[[np.linalg.norm(q - med) * 1000 < 2.0 for q in pos]], axis=0).max() * 1000)
                print(f"Plaque trouvée et FIGÉE ({len(good)} images, dispersion {spread:.2f} mm) : "
                      f"x {t[0]*1000:.1f}  y {t[1]*1000:.1f}  z {t[2]*1000:.1f} mm (repère caméra)."
                      + (" Elle ne sera plus recherchée (F pour recommencer)." if PLATE_FIXED else ""))
                self.T = np.eye(4)
                self.T[:3, :3], self.T[:3, 3] = R, t
                self.n, self.samples = PLATE_LOCK_FRAMES, []
            return
        if PLATE_FIXED:                          # position figée : on n'y touche plus
            return
        d_mm = np.linalg.norm(T_meas[:3, 3] - self.T[:3, 3]) * 1000
        d_deg = rot_angle_deg(self.T[:3, :3], T_meas[:3, :3])
        if d_mm > PLATE_MOVE_MM or d_deg > PLATE_MOVE_DEG:
            self.bad += 1
            if self.bad >= PLATE_MOVE_FRAMES:    # la plaque a vraiment bougé
                self.reset()
                self.samples.append(T_meas)
            return
        self.bad = 0                             # mesure cohérente : on affine la moyenne
        self.n = min(self.n + 1, PLATE_MAX_SAMPLES)
        w = 1.0 / self.n
        self.T[:3, 3] += w * (T_meas[:3, 3] - self.T[:3, 3])
        self.T[:3, :3] = orthonormalize(self.T[:3, :3] + w * (T_meas[:3, :3] - self.T[:3, :3]))

    def describe(self, raw_status):
        if self.T is not None and PLATE_FIXED:
            return f"FIXEE au demarrage ({self.n} images) - F pour la rechercher a nouveau"
        if self.T is not None:
            return f"FIGE (moyenne de {self.n} poses)" + ("  deplacement ?" if self.bad else "")
        return f"apprentissage {len(self.samples)}/{PLATE_LOCK_FRAMES} | {raw_status}"


class FrameGrabber:
    """Lit la caméra en continu dans un fil séparé et ne garde que la dernière image."""

    def __init__(self, cap):
        self.cap, self.lock = cap, threading.Lock()
        self.frame, self.t, self.n, self.running = None, 0.0, 0, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            if not self.cap.grab():              # attend l'image suivante
                time.sleep(0.005)
                continue
            t = time.perf_counter()              # horodatage à l'arrivée, avant le décodage
            ok, f = self.cap.retrieve()
            if not ok:
                continue
            with self.lock:
                self.frame, self.t, self.n = f, t, self.n + 1

    def read(self, last_n, timeout=2.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self.lock:
                if self.frame is not None and self.n != last_n:
                    return self.frame, self.t, self.n
            time.sleep(0.001)
        return None, 0.0, last_n

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def detect_in_rois(detector, gray, rois):
    """Détecte les marqueurs dans des zones de l'image et ramène les coins en coordonnées image."""
    all_c, all_i, seen = [], [], set()
    for x0, y0, x1, y1 in rois:
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        c, i, _ = detector.detectMarkers(gray[y0:y1, x0:x1])
        if i is None:
            continue
        for cc, ii in zip(c, np.asarray(i).ravel()):
            if int(ii) in seen:
                continue
            seen.add(int(ii))
            all_c.append(np.asarray(cc, np.float32).reshape(1, 4, 2) + np.array([x0, y0], np.float32))
            all_i.append(int(ii))
    if not all_i:
        return (), None
    return tuple(all_c), np.array(all_i, dtype=np.int32).reshape(-1, 1)


def _clip_cov(C, lo, hi):
    """Covariance dont les écarts-types principaux sont bornés à [lo, hi]."""
    w, V = np.linalg.eigh((C + C.T) / 2)
    return (V * np.clip(w, lo * lo, hi * hi)) @ V.T


class PoseStabilizer:
    """Rend la pose affichée fixe quand l'instrument ne bouge pas (posé ou tenu en main) et la
    laisse suivre le geste sans saut quand il bouge. Voir USE_STABILIZER."""

    def __init__(self, T, t):
        self.T = T.copy()                        # pose affichée
        self.hist = deque()                      # (t, position mm, rotation) des poses filtrées
        self.Cp = STAB_INIT_MM ** 2 * np.eye(3)  # bruit de la moyenne courte (mm²)
        self.Cr = STAB_INIT_DEG ** 2 * np.eye(3)
        self.n, self.g, self.z = STAB_N0, 0.0, 0.0

    @property
    def still(self):
        return self.g == 0.0 and self.n >= STAB_STILL_N

    def _noise(self, X, tt):
        """Covariances (position, rotation) de la moyenne courte, tendance linéaire retirée."""
        k = STAB_AVG_N
        c = np.cumsum(np.vstack([np.zeros((1, 6)), X]), axis=0)
        Xs = (c[k:] - c[:-k]) / k                # moyenne glissante sur k images
        ts = tt[k - 1:] - tt[k - 1:].mean()
        den = float(ts @ ts)
        if den <= 0:
            return None
        Xc = Xs - Xs.mean(axis=0)
        res = Xc - np.outer(ts, ts @ Xc / den)
        C = res.T @ res / max(len(res) - 2, 1) * STAB_NOISE_GAIN ** 2
        return C[:3, :3], C[3:, 3:]

    def update(self, T_f, t):
        """T_f : pose filtrée (repère plaque). Renvoie la pose à afficher."""
        R_f = T_f[:3, :3]
        self.hist.append((t, T_f[:3, 3] * 1000, R_f.copy()))
        while t - self.hist[0][0] > STAB_WIN_S:
            self.hist.popleft()
        N = len(self.hist)
        # poses de la fenêtre dans l'espace tangent de la pose courante : [position, rotation (deg)]
        X = np.array([np.r_[h[1], np.degrees(cv2.Rodrigues(R_f.T @ h[2])[0].ravel())] for h in self.hist])
        if N >= 3 * STAB_AVG_N:                  # estimation continue du bruit
            est = self._noise(X, np.array([h[0] for h in self.hist]))
            if est is not None:
                a = STAB_NOISE_RATE
                self.Cp = (1 - a) * self.Cp + a * est[0]
                self.Cr = (1 - a) * self.Cr + a * est[1]
        Cp = _clip_cov(self.Cp, STAB_MIN_MM, STAB_MAX_MM)
        Cr = _clip_cov(self.Cr, STAB_MIN_DEG, STAB_MAX_DEG)
        avg = X[-min(N, STAB_AVG_N):].mean(axis=0)                   # moyenne courte
        R_avg = R_f @ cv2.Rodrigues(np.radians(avg[3:]))[0]
        ep_a = avg[:3] - self.T[:3, 3] * 1000                        # écart moyenne courte / affichage
        er_a = np.degrees(cv2.Rodrigues(self.T[:3, :3].T @ R_avg)[0].ravel())
        ep_f = (T_f[:3, 3] - self.T[:3, 3]) * 1000                   # écart pose filtrée / affichage
        er_f = np.degrees(cv2.Rodrigues(self.T[:3, :3].T @ R_f)[0].ravel())
        self.z = float(np.sqrt(max(ep_a @ np.linalg.solve(Cp, ep_a), er_a @ np.linalg.solve(Cr, er_a))))
        x = min(max((self.z - STAB_Z0) / (STAB_Z1 - STAB_Z0), 0.0), 1.0)
        self.g = x * x * (3 - 2 * x)             # gain de suivi : 0 (immobile) ... 1 (geste)
        if self.g == 0.0:
            self.n += 1
        else:
            self.n = max(STAB_N0, int(self.n * (1 - self.g)))
        gain = max(self.g, 1.0 / min(self.n, STAB_N_MAX))
        # cible : la moyenne courte à l'arrêt (moins bruitée), la pose filtrée en plein geste (sans retard)
        ep = (1 - self.g) * ep_a + self.g * ep_f
        er = (1 - self.g) * er_a + self.g * er_f
        self.T[:3, 3] += gain * ep / 1000
        self.T[:3, :3] = orthonormalize(self.T[:3, :3] @ cv2.Rodrigues(np.radians(gain * er))[0])
        return self.T.copy()


class Tracker:
    """Traitement d'une image : détection, poses, plaque figée, filtrage de Kalman."""
    INSTRUMENTS = ("sonde", "aiguille")

    def __init__(self, K, dist, size):
        self.K, self.dist, self.size = K, dist, size
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
        if USE_ARUCO3:
            params.useAruco3Detection = True
            params.minMarkerLengthRatioOriginalImg = ARUCO3_MIN_RATIO
        self.params = params
        self.detector = cv2.aruco.ArucoDetector(DICT, params)

        self.boards = {
            "sonde": tool_board(PROBE_IDS_START),
            "aiguille": tool_board(NEEDLE_IDS_START),
            "fantome": phantom_board(),
        }
        self.board_pts = {n: np.concatenate(b.getObjPoints()).astype(np.float64)
                          for n, b in self.boards.items()}
        self.prev = {n: None for n in self.boards}
        self.plate = PlateLock()
        self.stab = {n: None for n in self.INSTRUMENTS}      # stabilisateurs d'affichage
        self.kf = {n: None for n in self.INSTRUMENTS}
        self.pf = {n: None for n in self.INSTRUMENTS}
        self.sf = {n: None for n in self.INSTRUMENTS}
        self.quality = {}
        self.shown = {n: None for n in self.INSTRUMENTS}   # pour la zone morte
        self.last_seen = {n: -1e9 for n in self.INSTRUMENTS}
        self.heads = {n: np.array([1.0, 0.0]) for n in self.INSTRUMENTS}
        self.frame_idx = 0
        self.force_full = False                  # scan complet de l'image (diagnostic)

    def _roi(self, name):
        proj, _ = cv2.projectPoints(self.board_pts[name], self.prev[name][0], self.prev[name][1],
                                    self.K, self.dist)
        proj = proj.reshape(-1, 2)
        (x0, y0), (x1, y1) = proj.min(axis=0), proj.max(axis=0)
        m = max(ROI_MARGIN_PX, 0.5 * max(x1 - x0, y1 - y0))
        w, h = self.size
        return (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m)))

    def process(self, gray, t):
        self.frame_idx += 1
        lost = [n for n in self.INSTRUMENTS if self.prev[n] is None]
        locked = USE_PLATE_LOCK and self.plate.T is not None and self.plate.bad == 0
        plate_learning = USE_PLATE_LOCK and not locked
        every = FULL_SCAN_EVERY_FIXED if (PLATE_FIXED and locked) else FULL_SCAN_EVERY
        full = (not USE_ROI or self.force_full or plate_learning or self.frame_idx % every == 0
                or (lost and self.frame_idx % FULL_SCAN_LOST_EVERY == 0)
                or len(lost) == len(self.INSTRUMENTS)
                or (not locked and self.prev["fantome"] is None))
        rois = []
        if full:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            names = [n for n in self.INSTRUMENTS if self.prev[n] is not None]
            if not locked:
                names.append("fantome")          # plaque mesurée à chaque image
            rois = [self._roi(n) for n in names]
            corners, ids = detect_in_rois(self.detector, gray, rois)

        T, status = {}, {}
        for name, board in self.boards.items():
            if name == "fantome" and locked and (PLATE_FIXED or not full):
                status[name] = ""                # plaque figée : pas besoin de la chercher ici
                continue
            res, status[name] = estimate_pose(board, corners, ids, self.K, self.dist, self.prev[name])
            self.prev[name] = res[:2] if res else None
            if res:
                T[name] = to_T(res[0], res[1])
                self.quality[name] = res[2:5]
        return self.filter_poses(T, status, t, full, corners, ids, rois)

    def measurement_cov(self, name, T_cam_obj, R_ph_cam):
        """Covariance (mm², repère plaque) de la position mesurée de l'objet `name`.
        Surchargée par le suivi stéréo (suivi_stereo.py)."""
        return measurement_cov(T_cam_obj, self.quality[name], self.K, R_ph_cam)

    def filter_poses(self, T, status, t, full=True, corners=(), ids=None, rois=()):
        """Plaque figée, filtrage et stabilisation des poses mesurées T (repère caméra).
        Séparé de la mesure pour que le suivi stéréo réutilise exactement le même filtrage."""
        if USE_PLATE_LOCK:
            if full:                             # (plaque figée : update ne change plus rien)
                self.plate.update(T.get("fantome"))
            T_ph = self.plate.T if self.plate.T is not None else T.get("fantome")
            status["fantome"] = self.plate.describe(status.get("fantome", ""))
        else:
            T_ph = T.get("fantome")

        filtered, rel, raw = {}, {}, {}
        if T_ph is not None:
            T_ph_inv = np.linalg.inv(T_ph)
            for n in self.INSTRUMENTS:
                recent = (t - self.last_seen[n]) <= KALMAN_COAST_S
                if not recent:
                    self.stab[n] = None
                if n in T:
                    T_rel = T_ph_inv @ T[n]
                    raw[n] = apply(T_rel, GRID_POINT[n]) * 1000
                    if FILTER == "lisse":
                        sf = self.sf[n]
                        if sf is None or not recent:
                            self.sf[n] = SmoothFilter(T_rel, t)
                            T_f = T_rel
                        else:
                            cov = self.measurement_cov(n, T[n], T_ph_inv[:3, :3])
                            T_f = sf.update(T_rel, cov, t)
                        p = apply(T_f, GRID_POINT[n]) * 1000
                    elif FILTER == "oneeuro":
                        pf = self.pf[n]
                        jump = pf is not None and np.linalg.norm(
                            pf.predict(t)[:3, 3] * 1000 - T_rel[:3, 3] * 1000) > KALMAN_RESET_MM
                        if pf is None or not recent or jump:
                            self.pf[n] = PoseFilter(T_rel, t)
                            T_f = T_rel
                        else:
                            T_f = pf.update(T_rel, t)
                        p = apply(T_f, GRID_POINT[n]) * 1000
                    elif FILTER == "kalman":
                        T_f, z, kf = T_rel, raw[n], self.kf[n]
                        if kf is None or not recent:
                            self.kf[n] = Kalman3D(z, t)
                            p = z
                        else:
                            pred = kf.predict(t)
                            if np.linalg.norm(z - pred) > KALMAN_RESET_MM:
                                self.kf[n] = Kalman3D(z, t)
                                p = z
                            else:
                                p = kf.update(z)
                    else:
                        T_f, p = T_rel, raw[n]
                    if USE_STABILIZER and FILTER != "aucun":
                        if FILTER == "kalman":         # ce filtre ne lisse que la position
                            T_f = T_rel.copy()
                            T_f[:3, 3] += (np.asarray(p, float) - raw[n]) / 1000
                        if self.stab[n] is None:
                            self.stab[n] = PoseStabilizer(T_f, t)
                        T_f = self.stab[n].update(T_f, t)
                        p = apply(T_f, GRID_POINT[n]) * 1000
                    p = np.array(p, float)
                    if DEADBAND_MM > 0 and self.shown[n] is not None and \
                            np.linalg.norm(p - self.shown[n]) < DEADBAND_MM:
                        p = self.shown[n]        # variation trop petite : affichage inchangé
                    self.shown[n] = p
                    head = T_f[:2, 0] / (np.linalg.norm(T_f[:2, 0]) + 1e-9)
                    self.heads[n] = head
                    self.last_seen[n] = t
                    rel[n] = T_f
                    filtered[n] = {"p": p, "head": head, "t": t, "coast": False,
                                   "still": self.stab[n] is not None and self.stab[n].still}
                elif recent and FILTER != "aucun":
                    # instrument masqué un instant : on prolonge son mouvement (ou sa pose figée)
                    if self.stab[n] is not None and self.stab[n].still:
                        rel[n] = self.stab[n].T.copy()
                        p = apply(rel[n], GRID_POINT[n]) * 1000
                    elif FILTER == "lisse" and self.sf[n] is not None:
                        rel[n] = self.sf[n].predict_pose(t)
                        p = apply(rel[n], GRID_POINT[n]) * 1000
                    elif FILTER == "oneeuro" and self.pf[n] is not None:
                        rel[n] = self.pf[n].predict(t)
                        p = apply(rel[n], GRID_POINT[n]) * 1000
                    elif FILTER == "kalman" and self.kf[n] is not None:
                        p = self.kf[n].predict(t).copy()
                    else:
                        continue
                    filtered[n] = {"p": p, "head": self.heads[n], "t": self.last_seen[n],
                                   "coast": True,
                                   "still": self.stab[n] is not None and self.stab[n].still}
        return {"T": T, "T_ph": T_ph, "status": status, "filtered": filtered,
                "corners": corners, "ids": ids,
                "rel": rel, "raw": raw, "full": full, "rois": rois}


MEASURE_S = 3.0


def print_stability(measure):
    """Écart-type des positions (mm) pendant que les cubes sont immobiles : brut vs filtré."""
    print("\n=== Stabilité (écart-type en mm, cubes immobiles) ===")
    for n, d in measure.items():
        if n == "orientation":
            continue
        if len(d["brut"]) < 10:
            print(f"{n:9s}: pas assez de mesures (cube non vu ?)")
            continue
        sb, sf = np.std(d["brut"], axis=0), np.std(d["filtre"], axis=0)
        print(f"{n:9s}: brut   x {sb[0]:.2f}  y {sb[1]:.2f}  z {sb[2]:.2f}   "
              f"| filtré x {sf[0]:.2f}  y {sf[1]:.2f}  z {sf[2]:.2f}   ({len(d['brut'])} images)")
    o = measure.get("orientation", [])
    if len(o) >= 10:
        keys = ("hors_plan", "dans_plan", "angle_3d", "pointe_plan_mm")
        sd = {k: np.std([v[k] for v in o]) for k in keys}
        print(f"orientation relative : hors plan {sd['hors_plan']:.2f} deg | dans plan "
              f"{sd['dans_plan']:.2f} deg | 3D {sd['angle_3d']:.2f} deg | pointe-plan "
              f"{sd['pointe_plan_mm']:.2f} mm   ({len(o)} images)")
        fk = [k for k in ("aig_inclinaison_deg", "sonde_inclinaison_deg", "profondeur_mm")
              if all(k in v for v in o)]
        if fk:
            print("repère fantôme       : " + " | ".join(
                f"{k} {np.std([v[k] for v in o]):.2f}" for k in fk))
    print("Repère : z = profondeur vers la table ; un z plus instable que x et y est normal.")
    if USE_STABILIZER:
        print("Stabilisateur actif : 'filtré' est la pose AFFICHÉE (~0 une fois l'instrument posé) ;"
              " 'brut' donne le vrai bruit de mesure.")
    print()


class MonoSource:
    """Source d'images : une seule caméra (programme d'origine). Le suivi stéréo fournit une
    autre source (suivi_stereo.StereoSource) avec les mêmes méthodes."""

    def __init__(self, cam_id, calib_size):
        self.cap = open_camera(cam_id)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Impossible de lire la caméra")
        self.size = (frame.shape[1], frame.shape[0])
        if self.size != calib_size:
            print(f"ATTENTION : image {self.size[0]}x{self.size[1]} mais calibration faite en "
                  f"{calib_size[0]}x{calib_size[1]}. Refais la calibration avec la même résolution.")
        self.grabber = FrameGrabber(self.cap) if USE_THREAD else None
        self.last_n = 0

    def read(self):
        """(image, instant de capture) ou (None, 0) si la caméra ne répond plus."""
        if self.grabber:
            frame, t_cap, self.last_n = self.grabber.read(self.last_n)
            return frame, t_cap
        if not self.cap.grab():
            return None, 0.0
        t_cap = time.perf_counter()              # horodatage à l'arrivée, avant le décodage
        ok, frame = self.cap.retrieve()
        return (frame, t_cap) if ok else (None, 0.0)

    def process(self, tracker, frame, t_cap):
        return tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), t_cap)

    def view(self, frame, out):
        """Image de fond de la fenêtre « suivi »."""
        return frame.copy()

    def info(self):
        return ""

    def close(self):
        if self.grabber:
            self.grabber.stop()
        else:
            self.cap.release()


def track(cam_id, calib_path):
    if PLATE_FIXED and not USE_PLATE_LOCK:
        raise SystemExit("PLATE_FIXED = True demande USE_PLATE_LOCK = True")
    data = np.load(calib_path)
    K, dist = data["K"], data["dist"]
    calib_size = tuple(int(v) for v in data["size"])
    load_calibrations()
    source = MonoSource(cam_id, calib_size)
    run_tracking(Tracker(K, dist, source.size), source, K, dist)


def run_tracking(tracker, source, K, dist):
    """Boucle de suivi (affichage, calibrations P/A/1-4, enregistrement...) commune au programme
    mono-caméra et au suivi stéréo. K, dist : caméra dont l'image est affichée (repère des poses)."""
    global p_needle_tip, needle_axis, T_probe, skin_plane, CAM_EXPOSURE
    grid_state = {n: None for n in Tracker.INSTRUMENTS}
    plot, log = OrientationPlot(), OrientationLog()
    pivot_recording, pivot_poses = False, []
    spin_recording, spin_R = False, []
    palp, palp_pts = None, {"sonde": [], "peau": []}
    diag = CubeDiag()
    t_last, fps = time.perf_counter(), 0.0
    measure, measure_t0 = None, 0.0
    t_disp = 0.0
    if any(geom_state.values()):
        print("Géométrie mesurée utilisée pour : " + ", ".join(
            n for n, f in (("sonde", PROBE_IDS_START), ("aiguille", NEEDLE_IDS_START)) if geom_state.get(f)))
    print("Touches : Q = quitter | P = pivot | A = axe aiguille | 1/2 = repère sonde | 3/4 = surface"
          " | 0 = effacer points | R = CSV orientation | F = réapprendre la plaque | M = stabilité")

    while True:
        frame, t_cap = source.read()
        if frame is None:
            print("Plus d'image de la caméra.")
            break
        out = source.process(tracker, frame, t_cap)
        T, T_ph, status = out["T"], out["T_ph"], out["status"]
        if diag.active:
            diag.update(tracker, out["corners"], out["ids"], T)
            tracker.force_full = diag.active

        # --- Orientation relative aiguille / sonde ---
        # Poses filtrées (repère plaque) si possible, sinon poses brutes (repère caméra) :
        # l'orientation relative ne dépend pas du repère commun choisi.
        orient, src = None, ""
        if "sonde" in out["rel"] and "aiguille" in out["rel"]:
            orient = relative_orientation(out["rel"]["sonde"], out["rel"]["aiguille"])
            orient.update(phantom_metrics(out["rel"]["sonde"], out["rel"]["aiguille"]))
            coast = any(out["filtered"][n]["coast"] for n in Tracker.INSTRUMENTS)
            src = "predit" if coast else ("filtre" if FILTER != "aucun" else "brut")
        elif "sonde" in T and "aiguille" in T:
            orient, src = relative_orientation(T["sonde"], T["aiguille"]), "brut"
        plot.add(t_cap, orient, src)
        log.write(t_cap, orient, src)
        if log.active and T_ph is not None:          # poses BRUTES pour le lissage hors ligne
            T_ph_inv = np.linalg.inv(T_ph)
            plate = "figee" if USE_PLATE_LOCK and tracker.plate.T is not None else "mesuree"
            for n in Tracker.INSTRUMENTS:
                if n in T:
                    err_px, n_used, _ = tracker.quality[n]
                    cov = tracker.measurement_cov(n, T[n], T_ph_inv[:3, :3]) \
                        / SMOOTH_MEAS_GAIN ** 2
                    log.write_pose(t_cap, n, T_ph_inv @ T[n], cov, n_used, err_px, plate)

        if pivot_recording and "aiguille" in T and T_ph is not None:
            # Poses exprimées dans le repère plaque : la calibration reste juste même si la
            # caméra bouge pendant l'enregistrement (le creux est solidaire du socle).
            pivot_poses.append(np.linalg.inv(T_ph) @ T["aiguille"])
        if spin_recording and "aiguille" in T and T_ph is not None:
            spin_R.append((np.linalg.inv(T_ph) @ T["aiguille"])[:3, :3])

        # Palpage (touches 1 et 3) : pointe moyennée sur PALPATE_FRAMES images MESURÉES (pas prédites)
        if palp is not None:
            p = None
            if palp["kind"] == "sonde" and "sonde" in T and "aiguille" in T:
                p = apply(np.linalg.inv(T["sonde"]) @ T["aiguille"], p_needle_tip)
            elif palp["kind"] == "peau" and "aiguille" in T and T_ph is not None:
                p = apply(np.linalg.inv(T_ph) @ T["aiguille"], p_needle_tip)
            if p is not None:
                palp["samples"].append(p)
            if len(palp["samples"]) >= PALPATE_FRAMES:
                smp = np.array(palp["samples"])
                std = float(np.linalg.norm(smp.std(axis=0)) * 1000)
                pts = palp_pts[palp["kind"]]
                if std > PALPATE_MAX_STD_MM:
                    print(f"  point refusé : la pointe a bougé ({std:.2f} mm), recommence")
                else:
                    pts.append(smp.mean(axis=0))
                    print(f"  point {len(pts)} ({palp['kind']}) : {np.round(pts[-1] * 1000, 1)} mm"
                          f"  (bruit {std:.2f} mm)")
                palp = None
            elif time.perf_counter() - palp["t0"] > PALPATE_TIMEOUT_S:
                print("  point refusé : objets pas assez vus pendant la saisie")
                palp = None

        for n, st in out["filtered"].items():
            grid_state[n] = st
        show = time.perf_counter() - t_disp >= 1.0 / DISPLAY_FPS
        if show:
            t_disp = time.perf_counter()
            cv2.imshow("grille 2D", draw_grid(grid_state, T_ph is not None))
            cv2.imshow("orientation relative", plot.draw(t_cap, log.active))

        lines = [f"{name}: {status[name]}" for name in tracker.boards]
        still = [n for n in Tracker.INSTRUMENTS if tracker.stab[n] is not None and tracker.stab[n].still]
        lines.append("calib: " + calib_summary() + (" | geom " + "/".join(
            n for n, f in (("sonde", PROBE_IDS_START), ("aiguille", NEEDLE_IDS_START)) if geom_state.get(f))
            if any(geom_state.values()) else "") + (f"  [palpage {palp['kind']}]" if palp else "")
                     + ("  | immobile: " + ", ".join(still) if still else ""))
        if "sonde" in out["rel"]:
            face = apply(out["rel"]["sonde"], P_PROBE_FACE) * 1000
            lines.append(f"sonde (fantome) mm: {face[0]:7.1f} {face[1]:7.1f} {face[2]:7.1f}")
        if "aiguille" in out["rel"]:
            tip = apply(out["rel"]["aiguille"], p_needle_tip) * 1000
            lines.append(f"pointe (fantome) mm: {tip[0]:7.1f} {tip[1]:7.1f} {tip[2]:7.1f}")
        if orient is not None:
            lines.append(f"aiguille/sonde: hors plan {orient['hors_plan']:+5.1f} | dans plan "
                         f"{orient['dans_plan']:+5.1f} | 3D {orient['angle_3d']:5.1f} deg")
            lines.append(f"pointe-plan image: {orient['pointe_plan_mm']:+6.1f} mm  [{src}]")
            if "aig_inclinaison_deg" in orient:
                lines.append(f"fantome ({orient['ref_plan']}): aiguille {orient['aig_inclinaison_deg']:4.1f} deg"
                             f" az {orient['aig_azimut_deg']:+6.1f} | sonde {orient['sonde_inclinaison_deg']:4.1f}"
                             f" deg rot {orient['sonde_rotation_deg']:+6.1f}")
            if "profondeur_mm" in orient:
                lines.append(f"profondeur pointe: {orient['profondeur_mm']:+6.1f} mm | inseree "
                             f"{orient.get('longueur_inseree_mm', float('nan')):+6.1f} mm")

        if measure is not None:                      # mesure de stabilité (touche M)
            for n in Tracker.INSTRUMENTS:
                if n in out["raw"] and not out["filtered"][n]["coast"]:
                    measure[n]["brut"].append(out["raw"][n])
                    measure[n]["filtre"].append(out["filtered"][n]["p"])
            if orient is not None and src != "predit":
                measure["orientation"].append(orient)
            left = MEASURE_S - (time.perf_counter() - measure_t0)
            lines.append(f"MESURE DE STABILITE : ne touche a rien ({left:3.1f} s)")
            if left <= 0:
                print_stability(measure)
                measure = None
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        scan = "scan complet" if out["full"] else "%d zone(s)" % len(out["rois"])
        lines.append(f"{fps:5.1f} fps | latence {1000 * (now - t_cap):4.0f} ms | {scan}" + source.info()
                     + ("  [PIVOT REC]" if pivot_recording else "")
                     + ("  [AXE REC]" if spin_recording else "")
                     + (f"  [DIAG {diag.n}/{DIAG_FRAMES}]" if diag.active else "")
                     + ("  [REC CSV]" if log.active else ""))
        if show:
            vis = source.view(frame, out)
            for x0, y0, x1, y1 in out["rois"]:
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 220), 1)
            for name, T_rel in out["rel"].items():       # axes dessinés à partir des poses filtrées
                Tn = T_ph @ T_rel
                cv2.drawFrameAxes(vis, K, dist, cv2.Rodrigues(Tn[:3, :3])[0], Tn[:3, 3], 0.03)
            if T_ph is not None:
                cv2.drawFrameAxes(vis, K, dist, cv2.Rodrigues(T_ph[:3, :3])[0], T_ph[:3, 3], 0.03)
            for i, txt in enumerate(lines):
                cv2.putText(vis, txt, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("suivi", vis)

        k = cv2.waitKey(1) & 0xFF
        key = chr(k).lower() if k < 128 else ""
        if key == "p":
            if pivot_recording:
                if len(pivot_poses) >= 50:
                    p_needle_tip, p_pivot, rms = pivot_calibration(pivot_poses)
                    print(f"Pointe (repère cube) mm : {np.round(p_needle_tip * 1000, 2)}  "
                          f"| résidu RMS : {rms * 1000:.2f} mm")
                    if rms * 1000 > PIVOT_MAX_RMS_MM:
                        print("  ATTENTION : résidu élevé (la pointe a glissé ? mouvement trop "
                              "faible ?). Recommence avec des inclinaisons plus amples.")
                    np.savez(_calib_file("pivot"), tip=p_needle_tip, rms=rms, forme=TOOL_SHAPE)
                    calib_state["pivot"] = True
                    print(f"  Calibration pivot sauvegardée dans {_calib_file('pivot')}")
                else:
                    print(f"Pivot : seulement {len(pivot_poses)} poses avec aiguille ET plaque vues "
                          f"(il en faut 50). Rien n'a été changé.")
            else:
                print("Pivot : pointe dans le creux du socle, fais tourner l'aiguille dans tous "
                      "les sens (cône d'au moins 30°), puis P pour terminer.")
            pivot_recording, pivot_poses = not pivot_recording, []
        elif key == "a":
            if spin_recording:
                if len(spin_R) >= 50:
                    a, rms_deg, spread, offset = spin_calibration(spin_R, p_needle_tip)
                    err_z = np.degrees(np.arccos(np.clip(-a[2], -1, 1)))
                    print(f"Axe aiguille (repère cube) : {np.round(a, 4)} | résidu {rms_deg:.2f} deg"
                          f" | rotation balayée {spread:.0f} deg | écart avec -Z supposé {err_z:.2f} deg")
                    if calib_state["pivot"]:
                        print(f"  distance centre du cube / axe de l'aiguille : {offset * 1000:.1f} mm")
                    if spread < SPIN_MIN_DEG:
                        print(f"  REFUSÉ : rotation insuffisante (il faut au moins {SPIN_MIN_DEG:g} deg)")
                    elif rms_deg > SPIN_MAX_RMS_DEG:
                        print("  REFUSÉ : résidu trop grand (l'aiguille a basculé dans le guide ?)")
                    else:
                        needle_axis = a
                        np.savez(_calib_file("axe"), axis=a, rms_deg=rms_deg, forme=TOOL_SHAPE)
                        calib_state["axe"] = True
                        print(f"  Axe sauvegardé dans {_calib_file('axe')}")
                else:
                    print(f"Axe : seulement {len(spin_R)} poses (il en faut 50). Rien n'a été changé.")
            else:
                print("Axe : glisse l'aiguille dans un guide droit FIXE (tube), fais-la tourner sur"
                      " elle-même d'au moins 90 deg sans la basculer, puis A pour terminer.")
            spin_recording, spin_R = not spin_recording, []
        elif key in ("1", "3") and palp is None:
            kind = "sonde" if key == "1" else "peau"
            if kind == "sonde" and not palp_pts["sonde"]:
                print("Repère sonde : point 1 = milieu du petit côté de la face, côté encoche ;"
                      " point 2 = milieu du petit côté opposé ; puis les 4 coins de la face (la face"
                      " est étroite : ces coins fixent l'inclinaison du plan). Touche 2 pour calculer.")
            if kind == "peau" and not palp_pts["peau"]:
                print("Surface : touche avec la pointe au moins 4 points bien répartis autour de la"
                      " zone de ponction, sans enfoncer. Touche 4 pour calculer.")
            palp = {"kind": kind, "samples": [], "t0": time.perf_counter()}
        elif key == "2":
            pts = np.array(palp_pts["sonde"])
            if len(pts) < 3:
                print(f"Repère sonde : {len(pts)} point(s), il en faut au moins 3")
            else:
                T_new, rms, length = probe_frame_from_points(pts)
                print(f"Repère sonde : planéité {rms * 1000:.2f} mm | longueur palpée {length * 1000:.1f} mm"
                      " (doit correspondre à la largeur de la face)")
                for i, ax in enumerate(("xS", "yS", "zS")):
                    dev = np.degrees(np.arccos(np.clip(T_new[:3, i] @ T_PROBE_DEFAULT[:3, i], -1, 1)))
                    print(f"  {ax} = {np.round(T_new[:3, i], 3)}  écart avec l'hypothèse par défaut {dev:.1f} deg")
                print(f"  origine = {np.round(T_new[:3, 3] * 1000, 1)} mm (P_PROBE_FACE supposé "
                      f"{np.round(P_PROBE_FACE * 1000, 1)})")
                if rms * 1000 > 1.0:
                    print("  ATTENTION : points peu coplanaires, vérifie le palpage")
                T_probe = T_new
                np.savez(_calib_file("sonde"), T=T_new, rms=rms, forme=TOOL_SHAPE)
                calib_state["sonde"] = True
                palp_pts["sonde"] = []
                print(f"  Repère sonde sauvegardé dans {_calib_file('sonde')}")
        elif key == "4":
            pts = np.array(palp_pts["peau"])
            if len(pts) < 3:
                print(f"Surface : {len(pts)} point(s), il en faut au moins 3 (4 ou plus conseillés)")
            else:
                plane, rms = skin_plane_from_points(pts)
                print(f"Surface du fantôme : normale {np.round(plane[:3], 3)} | écart au plan "
                      f"{rms * 1000:.2f} mm" + ("  ATTENTION : surface courbe ?" if rms * 1000 > 1.5 else ""))
                skin_plane = plane
                np.savez(_calib_file("peau"), plane=plane, rms=rms, forme=TOOL_SHAPE)
                calib_state["peau"] = True
                palp_pts["peau"] = []
                print(f"  Surface sauvegardée dans {_calib_file('peau')}")
        elif key == "d" and not diag.active:
            diag.start()
            tracker.force_full = True
            print("Diagnostic : tourne lentement la sonde et l'aiguille pour montrer plusieurs faces...")
        elif key == "0":
            palp, palp_pts = None, {"sonde": [], "peau": []}
            print("Points palpés effacés")
        elif key == "r":
            log.stop() if log.active else log.start(t_cap)
        elif key == "m":
            measure = {n: {"brut": [], "filtre": []} for n in Tracker.INSTRUMENTS}
            measure["orientation"] = []
            measure_t0 = time.perf_counter()
            print(f"Mesure de stabilité pendant {MEASURE_S:g} s : ne touche plus aux cubes")
        elif k in (ord("+"), ord("="), ord("-")) and CAM_EXPOSURE is not None:
            CAM_EXPOSURE += 1 if k != ord("-") else -1
            for c in getattr(source, "caps", lambda: [getattr(source, "cap", None)])():
                if c is not None:
                    set_exposure(c, CAM_BACKEND, CAM_EXPOSURE)
            print(f"Exposition : {CAM_EXPOSURE}  (à reporter dans --exposure ; la calibration reste valable)")
        elif key == "f":
            tracker.plate.reset()
            print("Position de la plaque : nouvelle recherche (laisse la plaque bien visible ~1 s)")
        elif key == "q":
            break

    log.stop()
    source.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["calib", "track", "cameras", "geometrie"])
    ap.add_argument("--objet", choices=["aiguille", "sonde", "les2"], default="les2",
                    help="mode geometrie : support(s) à mesurer (par défaut les deux)")
    ap.add_argument("--exposure", type=float, default=None,
                    help="exposition fixe (Windows/DirectShow : -13 court ... -1 long, souvent -7)")
    ap.add_argument("--gain", type=float, default=None, help="gain fixe de la caméra")
    ap.add_argument("--cam", type=parse_cam, default=0,
                    help="numéro de caméra (0, 1...) ou adresse d'un flux (http://IP:4747/video)")
    ap.add_argument("--out", default="calib.npz")
    ap.add_argument("--calib", default="calib.npz")
    ap.add_argument("--width", type=int, default=CAM_SIZE[0])
    ap.add_argument("--height", type=int, default=CAM_SIZE[1])
    args = ap.parse_args()
    CAM_SIZE = (args.width, args.height)
    if args.exposure is not None:
        CAM_EXPOSURE = args.exposure
    if args.gain is not None:
        CAM_GAIN = args.gain
    # Fichiers rangés à côté du script, quel que soit le dossier du terminal
    script_dir = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = script_dir

    def _here(p):
        return p if os.path.isabs(p) else os.path.join(script_dir, p)

    args.out, args.calib = _here(args.out), _here(args.calib)
    if args.mode is None:   # lancement sans argument (bouton "Run" d'un éditeur, double-clic...)
        print("Que veux-tu faire ?\n  1 = calibrer la caméra\n  2 = suivre les objets"
              "\n  3 = lister les caméras disponibles\n  4 = mesurer la géométrie d'un dodécaèdre")
        choix = input("Ton choix (1, 2, 3 ou 4) : ").strip()
        args.mode = {"1": "calib", "3": "cameras", "4": "geometrie"}.get(choix, "track")
        if args.mode == "geometrie":
            obj = input("Quel objet ? 1 = aiguille, 2 = sonde, 3 = les deux [1] : ").strip()
            args.objet = {"2": "sonde", "3": "les2"}.get(obj, "aiguille")
        if args.mode != "cameras":
            cam = input(f"Numéro de caméra ou adresse du flux [Entrée = {args.cam}] : ").strip()
            if cam:
                args.cam = parse_cam(cam)
    if args.mode == "cameras":
        list_cameras()
        sys.exit(0)
    if args.mode == "calib":
        calibrate(args.cam, args.out)
    elif args.mode == "geometrie":
        geometry_mode(args.cam, args.calib,
                      ("sonde", "aiguille") if args.objet == "les2" else (args.objet,))
    else:
        track(args.cam, args.calib)