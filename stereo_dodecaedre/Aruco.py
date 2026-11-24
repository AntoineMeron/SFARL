"""
Génère les feuilles de marqueurs à imprimer pour poc_tracking_aruco.py
 
    pip install opencv-contrib-python numpy pillow
    python Aruco.py
 
Produit 3 PDF à imprimer en TAILLE RÉELLE (100 %, pas "ajuster à la page") :
    1_cubes_sonde_aiguille.pdf   ids 0-4 (sonde) et 5-9 (aiguille)
    2_plaque_fantome.pdf         ids 20-31, grille 4x3
    3_planche_charuco.pdf        calibration caméra (A4 paysage)
Chaque feuille porte un trait de contrôle qui doit mesurer 100 mm.
Les dimensions ci-dessous (en mm) doivent correspondre à celles du script de suivi.
"""
try:
    import cv2
    import cv2.aruco
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Dépendances manquantes. Installez-les avec : pip install opencv-contrib-python numpy pillow"
    ) from exc

DPI = 300
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
 
CUBE_EDGE_MM = 32.0          # = CUBE_EDGE du suivi (0.032) ; reporter la valeur MESURÉE dans les deux
CUBE_MARKER_MM = 24.0
PROBE_IDS_START = 0
NEEDLE_IDS_START = 5
 
PH_MARKER_MM = 30.0
PH_SEP_MM = 6.0
PHANTOM_IDS_START = 20
 
CH_SQUARES = (7, 5)
CH_SQUARE_MM = 30.0
CH_MARKER_MM = 22.0
 
# Même ordre que cube_board() dans poc_tracking_aruco.py
FACES = [("+Z dessus", "haut -> +Y"), ("+X", "haut -> +Z"), ("-X", "haut -> +Z"),
         ("+Y", "haut -> +Z"), ("-Y", "haut -> +Z")]
 
 
def px(mm):
    return int(round(mm * DPI / 25.4))
 
 
def new_sheet(landscape=False):
    w, h = (px(297), px(210)) if landscape else (px(210), px(297))
    return np.full((h, w), 255, np.uint8)
 
 
def paste(sheet, img, x, y):
    h, w = img.shape[:2]
    sheet[y:y + h, x:x + w] = img
 
 
def text(sheet, s, x, y, scale=1.0):
    cv2.putText(sheet, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)
 
 
def control_line(sheet, x, y):
    cv2.line(sheet, (x, y), (x + px(100), y), 0, 3)
    for dx in (0, px(100)):
        cv2.line(sheet, (x + dx, y - px(2)), (x + dx, y + px(2)), 0, 3)
    text(sheet, "Controle d'echelle : ce trait doit mesurer 100 mm", x, y - px(4), 0.9)
 
 
def save_pdf(sheet, name):
    Image.fromarray(sheet).save(name, resolution=DPI)
    print(f"-> {name}")
 
 
def cube_sheet():
    s = new_sheet()
    text(s, "Cubes : decouper sur le trait gris. Le triangle indique le HAUT du marqueur.",
         px(10), px(12), 1.0)
    e = px(CUBE_EDGE_MM)
    off = (e - px(CUBE_MARKER_MM)) // 2
    for row, (name, start) in enumerate([("SONDE", PROBE_IDS_START),
                                         ("AIGUILLE", NEEDLE_IDS_START)]):
        y0 = px(28 + row * 75)
        text(s, name, px(10), y0, 1.3)
        for i, (face, note) in enumerate(FACES):
            x, y = px(10 + i * 39), y0 + px(12)
            # triangle "haut" au-dessus de la face
            cx = x + e // 2
            tri = np.array([[cx, y - px(6)], [cx - px(2), y - px(2)], [cx + px(2), y - px(2)]],
                           dtype=np.int32)
            cv2.fillPoly(s, [tri], 0)
            cv2.rectangle(s, (x, y), (x + e, y + e), 170, 2)
            marker = cv2.aruco.generateImageMarker(DICT, start + i, px(CUBE_MARKER_MM))
            paste(s, marker, x + off, y + off)
            text(s, f"id {start + i}", x, y + e + px(6), 0.9)
            text(s, face, x, y + e + px(11), 0.9)
            text(s, note, x, y + e + px(16), 0.8)
    notes = [
        "MONTAGE (identique pour les deux cubes) :",
        "- Vue de dessus, face +Z vers soi : +X a droite, +Y en haut, -X a gauche, -Y en bas.",
        "- Faces laterales : le triangle (haut du marqueur) du cote de la face +Z.",
        "- Face -Z (sans marqueur) = face de fixation sur l'instrument.",
        "SONDE : face -Z vers le transducteur ; axe +X parallele au grand cote de la face,",
        "        oriente de l'encoche (repere) de la sonde vers le cote oppose.",
        "AIGUILLE : face -Z vers la pointe ; axe Z du cube dans l'axe de l'aiguille.",
        "Puis calibrer dans le suivi : P (pivot), A (axe aiguille), 1/2 (repere sonde).",
        f"Mesurer l'arete reelle au pied a coulisse (theorique {CUBE_EDGE_MM:g} mm) :",
        "la reporter dans CUBE_EDGE_MM (ici) ET CUBE_EDGE (poc_tracking_aruco.py).",
    ]
    for i, line in enumerate(notes):
        text(s, line, px(10), px(185 + 6.5 * i), 0.8)
    control_line(s, px(10), px(260))
    save_pdf(s, "1_cubes_sonde_aiguille.pdf")
 
 
def phantom_sheet():
    s = new_sheet()
    text(s, f"Plaque fantome : ids {PHANTOM_IDS_START}-{PHANTOM_IDS_START + 11}, "
            f"marqueurs {PH_MARKER_MM:g} mm, espace {PH_SEP_MM:g} mm", px(10), px(12), 1.0)
    w_mm = 4 * PH_MARKER_MM + 3 * PH_SEP_MM
    h_mm = 3 * PH_MARKER_MM + 2 * PH_SEP_MM
    board = cv2.aruco.GridBoard((4, 3), PH_MARKER_MM / 1000, PH_SEP_MM / 1000, DICT,
                                np.arange(PHANTOM_IDS_START, PHANTOM_IDS_START + 12, dtype=np.int32))
    img = board.generateImage((px(w_mm), px(h_mm)), marginSize=0, borderBits=1)
    paste(s, img, px(20), px(30))
    control_line(s, px(20), px(160))
    save_pdf(s, "2_plaque_fantome.pdf")
 
 
def charuco_sheet():
    s = new_sheet(landscape=True)
    text(s, f"Planche ChArUco {CH_SQUARES[0]}x{CH_SQUARES[1]} : cases {CH_SQUARE_MM:g} mm, "
            f"marqueurs {CH_MARKER_MM:g} mm", px(10), px(12), 1.0)
    board = cv2.aruco.CharucoBoard(CH_SQUARES, CH_SQUARE_MM / 1000, CH_MARKER_MM / 1000, DICT)
    w_mm, h_mm = CH_SQUARES[0] * CH_SQUARE_MM, CH_SQUARES[1] * CH_SQUARE_MM
    img = board.generateImage((px(w_mm), px(h_mm)), marginSize=0, borderBits=1)
    paste(s, img, px(15), px(18))
    control_line(s, px(15), px(200))
    save_pdf(s, "3_planche_charuco.pdf")
 
 
if __name__ == "__main__":
    cube_sheet()
    phantom_sheet()
    charuco_sheet()