"""
Dodécaèdres de marqueurs ArUco pour la sonde et l'aiguille (SFALR)

    pip install opencv-contrib-python numpy pillow
    python dodecaedre.py                 # les deux feuilles (sonde + aiguille), arête 18,2 mm
    python dodecaedre.py --objet sonde   # une seule des deux feuilles
    python dodecaedre.py --arete 20      # autre taille (arête du dodécaèdre, en mm)
    python dodecaedre.py --patron        # ajoute une page de patron à plier (prototype en carton)

Produit un PDF par objet à imprimer en TAILLE RÉELLE (100 %, pas "ajuster à la page") : 11 autocollants
pentagonaux à coller sur un dodécaèdre imprimé en 3D, avec sous chacun sa face (F0 à F10) et le
sens de pose, et un schéma de montage. Trait de contrôle de 100 mm sur chaque page.

Convention (identique pour les autocollants, le patron et le suivi) :
    - face 11 = face de FIXATION (dessous, sans marqueur), face 0 = dessus ;
    - couronne haute : faces 1 à 5, dans le sens INVERSE des aiguilles d'une montre vu de dessus ;
    - couronne basse : faces 6 à 10, la face 6 étant sous la jonction des faces 1 et 2,
      puis dans le même sens ;
    - faces latérales : le triangle de l'autocollant pointe vers le HAUT (vers la face 0) ;
      face 0 : le triangle pointe vers la face 1 ;
    - les faces ne sont pas alignées sur les axes comme celles du cube : on les désigne par leur
      numéro F0 à F11 (F0 = +Z, F1 dans la direction +X) ;
    - identifiants : face k -> id de départ + k (DICT_4X4_50), un jeu d'ids PAR OBJET :
        sonde    : ids 0 à 10   (remplacent ceux des anciens cubes sonde 0-4 et aiguille 5-9)
        aiguille : ids 32 à 42
        plaque   : ids 20 à 31 (inchangée)
      Les anciens cubes ne doivent donc plus être dans le champ de la caméra.
Repère du dodécaèdre : origine au centre, +Z vers la face 0, +X vers la face 1.
"""
import argparse
import os

try:
    import cv2
    import cv2.aruco
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Dépendances manquantes. Installez-les avec : pip install opencv-contrib-python numpy pillow"
    ) from exc

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
EDGE_MM = 18.2               # arête du dodécaèdre (diamètre sommet à sommet ~ 2,8 x arête)
IDS_START = 32               # faces 0..10 -> ids 32..42 (remplacé selon l'objet, voir OBJECTS)
# objet -> (premier id, nom du fichier) ; ids uniques entre objets et hors plaque (20-31)
OBJECTS = {"sonde": (0, "5_dodecaedre_sonde.pdf"),
           "aiguille": (32, "4_dodecaedre_aiguille.pdf")}
PLATE_IDS = range(20, 32)
OBJECT_NAME = "aiguille"
QUIET_MODULES = 1.0          # marge blanche autour du marqueur (en "cases" du marqueur)
N_FACES_MARKED = 11          # la face 11 sert à la fixation
DPI = 600
PHI = (1 + 5 ** 0.5) / 2


# ---------------------------------------------------------------------------
# Géométrie
def _rot_to(a, b):
    """Rotation qui amène le vecteur unitaire a sur b."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def dodeca_geometry(edge):
    """Sommets (20, 3) et faces numérotées selon la convention (liste de 12 dicts :
    'v' indices des sommets dans le sens direct vu de l'extérieur, 'c' centre, 'u', 'vv', 'n')."""
    s = edge / (2 / PHI)                         # le dodécaèdre "canonique" a une arête 2/phi
    V = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for a in (-1, 1):
        for b in (-1, 1):
            V += [(0, a / PHI, b * PHI), (a / PHI, b * PHI, 0), (a * PHI, 0, b / PHI)]
    V = np.array(V, float) * s
    N = []
    for a in (-1, 1):
        for b in (-1, 1):
            N += [(0, a * PHI, b), (b, 0, a * PHI), (a * PHI, b, 0)]
    N = np.array(N, float)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    # une face vers +Z, puis une face de la couronne haute vers +X
    R = _rot_to(N[0], np.array([0.0, 0.0, 1.0]))
    V, N = V @ R.T, N @ R.T
    up = [i for i in range(12) if 0.3 < N[i, 2] < 0.6]
    az = np.arctan2(N[up[0], 1], N[up[0], 0])
    Rz = np.array([[np.cos(-az), -np.sin(-az), 0], [np.sin(-az), np.cos(-az), 0], [0, 0, 1]])
    V, N = V @ Rz.T, N @ Rz.T

    def azim(n):
        return round(float(np.degrees(np.arctan2(n[1], n[0]))), 6) % 360

    top = int(np.argmax(N[:, 2]))
    bottom = int(np.argmin(N[:, 2]))
    upper = sorted([i for i in range(12) if 0.3 < N[i, 2] < 0.6], key=lambda i: azim(N[i]))
    lower = sorted([i for i in range(12) if -0.6 < N[i, 2] < -0.3], key=lambda i: azim(N[i]))
    order = [top] + upper + lower + [bottom]
    assert len(set(order)) == 12
    assert np.allclose([azim(N[i]) for i in upper], [0, 72, 144, 216, 288], atol=1e-6)
    assert np.allclose([azim(N[i]) for i in lower], [36, 108, 180, 252, 324], atol=1e-6)

    faces = []
    for k, i in enumerate(order):
        n = N[i]
        d = V @ n
        idx = np.where(d > d.max() - 1e-9 * s)[0]
        assert len(idx) == 5
        c = V[idx].mean(axis=0)
        if k == 0:
            vv = np.array([1.0, 0.0, 0.0])                       # vers la face 1
        elif k == 11:
            vv = np.array([1.0, 0.0, 0.0])
        else:
            z = np.array([0.0, 0.0, 1.0])
            vv = z - (z @ n) * n                                 # vers le haut
            vv /= np.linalg.norm(vv)
        u = np.cross(vv, n)                                      # u x vv = n
        ang = np.arctan2((V[idx] - c) @ vv, (V[idx] - c) @ u)
        faces.append({"v": idx[np.argsort(ang)], "c": c, "u": u, "vv": vv, "n": n})
    return V, faces


def marker_len(edge, quiet=QUIET_MODULES):
    """Plus grand marqueur centré (avec sa marge blanche) dans une face pentagonale."""
    r = edge / (2 * np.tan(np.radians(36)))                    # rayon inscrit
    side_with_quiet = 2 * r / (np.cos(np.radians(54)) + np.sin(np.radians(54)))
    side = side_with_quiet * 6 / (6 + 2 * quiet)               # marqueur 4x4 = 6 cases avec bordure
    return np.floor(side * 10 + 1e-9) / 10                      # arrondi à 0,1 mm près (vers le bas)


def dodeca_faces(edge):
    """Faces marquées (0 à 10) au format de cube_faces() du suivi : (c, u, v, n), en mètres si
    edge est en mètres."""
    _, faces = dodeca_geometry(edge)
    return [(f["c"], f["u"], f["vv"], f["n"]) for f in faces[:N_FACES_MARKED]]


def dodeca_board(first_id, edge, mlen):
    """Planche ArUco du dodécaèdre pour le suivi (edge et mlen dans la même unité)."""
    m = mlen / 2
    obj = []
    for c, u, v, _ in dodeca_faces(edge):
        obj.append(np.array([c - m * u + m * v, c + m * u + m * v,
                             c + m * u - m * v, c - m * u - m * v], np.float32))
    return cv2.aruco.Board(obj, DICT, np.arange(first_id, first_id + len(obj), dtype=np.int32))


# ---------------------------------------------------------------------------
# Dessin (feuille A4 en pixels, 600 dpi)
def px(mm):
    return int(round(mm * DPI / 25.4))


def new_sheet():
    return np.full((px(297), px(210)), 255, np.uint8)


def text(sheet, s, x_mm, y_mm, scale=1.0, thick=3):
    cv2.putText(sheet, s, (px(x_mm), px(y_mm)), cv2.FONT_HERSHEY_SIMPLEX, scale * DPI / 300, 0,
                thick, cv2.LINE_AA)


def control_line(sheet, x_mm, y_mm):
    cv2.line(sheet, (px(x_mm), px(y_mm)), (px(x_mm + 100), px(y_mm)), 0, 5)
    for dx in (0, 100):
        cv2.line(sheet, (px(x_mm + dx), px(y_mm - 2)), (px(x_mm + dx), px(y_mm + 2)), 0, 5)
    text(sheet, "Controle d'echelle : ce trait doit mesurer 100 mm", x_mm, y_mm - 4, 0.8)


def dashed_poly(sheet, pts_mm, closed=True, dash=1.5, gap=1.0, thick=3):
    pts = [np.array(p, float) for p in pts_mm]
    n = len(pts) if closed else len(pts) - 1
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        L = np.linalg.norm(b - a)
        t = 0.0
        while t < L:
            p0 = a + (b - a) * t / L
            p1 = a + (b - a) * min(t + dash, L) / L
            cv2.line(sheet, (px(p0[0]), px(p0[1])), (px(p1[0]), px(p1[1])), 0, thick)
            t += dash + gap


def draw_marker(sheet, marker_id, corners_mm):
    """Marqueur posé sur le quadrilatère corners_mm (HG, HD, BD, BG), à l'échelle du papier."""
    size = 600
    img = cv2.aruco.generateImageMarker(DICT, marker_id, size)
    src = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    dst = np.float32([[px(x), px(y)] for x, y in corners_mm])
    H = cv2.getPerspectiveTransform(src, dst)
    h, w = sheet.shape
    warped = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    mask = cv2.warpPerspective(np.full((size, size), 255, np.uint8), H, (w, h),
                               flags=cv2.INTER_NEAREST)
    sheet[mask > 0] = warped[mask > 0]


def draw_face(sheet, k, poly_mm, to_sheet, face, mlen, edge, outline=True):
    """Pentagone (contour), marqueur, triangle d'orientation et numéro, pour la face k."""
    if outline:
        cv2.polylines(sheet, [np.array([[px(x), px(y)] for x, y in poly_mm], np.int32)], True, 0, 3)
    if k >= N_FACES_MARKED:
        cx, cy = to_sheet(np.zeros(2))
        text(sheet, "FIXATION", cx - edge * 0.33, cy, 0.55, 2)
        text(sheet, "(face 11)", cx - edge * 0.28, cy + 3.5, 0.5, 2)
        return
    m = mlen / 2
    local = [(-m, m), (m, m), (m, -m), (-m, -m)]           # (u, v) : HG, HD, BD, BG
    draw_marker(sheet, IDS_START + k, [to_sheet(np.array(p)) for p in local])
    r = edge / (2 * np.tan(np.radians(36)))
    # triangle "haut" (dans la bande libre au-dessus du marqueur, hors marge blanche)
    top = m * (6 + 2 * QUIET_MODULES) / 6
    yb = top + 0.25 * (r - top) if r - top > 2.0 else top
    tri = [to_sheet(np.array(p)) for p in ((0, yb + 1.6), (-1.1, yb), (1.1, yb))]
    cv2.fillPoly(sheet, [np.array([[px(x), px(y)] for x, y in tri], np.int32)], 0)
    # numéro de face dans la pointe opposée
    lx, ly = to_sheet(np.array([0.0, -(top + 0.45 * (r - top))]))
    text(sheet, str(k), lx - (1.1 if k < 10 else 2.0), ly + 1.0, 0.5, 2)


def face_local_poly(face, V):
    """Sommets de la face en coordonnées locales (u, v), centre = origine."""
    P = V[face["v"]] - face["c"]
    return np.stack([P @ face["u"], P @ face["vv"]], axis=1)


# ---------------------------------------------------------------------------
def face_labels(k):
    """Texte imprimé sous l'autocollant de la face k (équivalent des "+X", "haut -> +Z" du cube)."""
    if k == 0:
        return [f"id {IDS_START}", "F0 : dessus (+Z)", "triangle -> F1"]
    if k <= 5:
        a, b = (k - 2) % 5 + 1, k % 5 + 1
        extra = " (+X)" if k == 1 else ""
        return [f"id {IDS_START + k}", f"F{k} : couronne haute{extra}",
                f"entre F{a} et F{b} ; triangle -> F0"]
    a = k - 5
    b = a % 5 + 1
    return [f"id {IDS_START + k}", f"F{k} : couronne basse",
            f"sous F{a}-F{b} ; triangle -> jonction F{a}/F{b}"]


def sticker_page(edge, mlen):
    V, faces = dodeca_geometry(edge)
    s = new_sheet()
    text(s, f"Dodecaedre {OBJECT_NAME.upper()} : arete {edge:g} mm, marqueurs {mlen:g} mm, ids {IDS_START}-"
            f"{IDS_START + N_FACES_MARKED - 1}", 10, 12, 0.9)
    text(s, "Decouper sur le contour. Le triangle pointe vers le HAUT (vers la face 0) ;", 10, 19, 0.8)
    text(s, "sur la face 0, il pointe vers la face 1. Le chiffre = numero de face.", 10, 25, 0.8)
    R = edge / (2 * np.sin(np.radians(36)))
    cell = max(2 * R + 10, 44)
    row_h = 2 * R + 24
    for k in range(N_FACES_MARKED):
        row, col = divmod(k, 4)
        cx, cy = 12 + cell / 2 + col * cell, 36 + R + row * row_h
        loc = face_local_poly(faces[k], V)
        to_sheet = lambda p, cx=cx, cy=cy: (cx + p[0], cy - p[1])
        draw_face(s, k, [to_sheet(p) for p in loc], to_sheet, faces[k], mlen, edge)
        x0, yl = cx - cell / 2 + 2, cy + 0.85 * R + 6
        for i, line in enumerate(face_labels(k)):
            text(s, line, x0, yl + 5 * i, 0.62, 2)
    # schéma de montage : vue de dessus (faces 0 à 5) et rappel pour la couronne basse
    y0 = 36 + 3 * row_h + 2
    text(s, "MONTAGE - vue de DESSUS (face 11 de fixation en dessous) :", 10, y0, 0.8)
    Vmax = float(np.max(np.linalg.norm(V[:, :2], axis=1)))
    sc = 30.0 / Vmax                                  # vue de dessus de ~60 mm de large
    ox, oy = 12 + 36, y0 + 44
    for k in range(6):
        P = V[faces[k]["v"]]
        pts = [(ox + sc * p[0], oy - sc * p[1]) for p in P]   # vu de dessus : y vers le haut
        cv2.polylines(s, [np.array([[px(x), px(y)] for x, y in pts], np.int32)], True, 0, 3)
        c = faces[k]["c"]
        text(s, f"F{k}", ox + sc * c[0] - 2.5, oy - sc * c[1] + 1.5, 0.8)
    # flèche courbe : sens inverse des aiguilles d'une montre (vu de dessus)
    rho = 36.0
    arc = [(ox + rho * np.cos(a), oy - rho * np.sin(a)) for a in np.radians(np.linspace(-30, 30, 25))]
    cv2.polylines(s, [np.array([[px(x), px(y)] for x, y in arc[:-1]], np.int32)], False, 0, 4)
    cv2.arrowedLine(s, (px(arc[-3][0]), px(arc[-3][1])), (px(arc[-1][0]), px(arc[-1][1])), 0, 4,
                    tipLength=1.5)
    notes = ["F0 : dessus. F11 : dessous (fixation).",
             "F1 a F5 : sens inverse des aiguilles",
             "d'une montre vu de dessus (fleche).",
             "Couronne basse : F6 sous la jonction",
             "de F1 et F2, F7 sous F2 et F3,",
             "... F10 sous F5 et F1.",
             "Conseil : graver les numeros F0-F11",
             "sur la piece imprimee en 3D.",
             "Le sens compte : un dodecaedre monte en",
             "miroir ne sera pas reconnu correctement."]
    for i, line in enumerate(notes):
        text(s, line, 95, y0 + 14 + 6 * i, 0.7)
    control_line(s, 10, 285)
    return s


def net_layout(edge):
    """Patron : deux "fleurs" (face 0 + couronne haute, face 11 + couronne basse) reliées par
    une arête ; on choisit la liaison sans chevauchement qui tient dans la page."""
    V, faces = dodeca_geometry(edge)
    edges = {}
    for k, f in enumerate(faces):
        for a, b in zip(f["v"], np.roll(f["v"], -1)):
            edges.setdefault(frozenset((a, b)), []).append(k)
    adj = {k: [] for k in range(12)}
    for e, ks in edges.items():
        adj[ks[0]].append((ks[1], tuple(e)))
        adj[ks[1]].append((ks[0], tuple(e)))
    best = None
    for up in range(1, 6):
        for low, _ in adj[up]:
            if not 6 <= low <= 10:
                continue
            tree = [(0, j) for j in range(1, 6)] + [(11, j) for j in range(6, 11)] + [(up, low)]
            lay = _unfold(V, faces, adj, tree)
            if lay is None:
                continue
            P = np.concatenate([p for p in lay["poly"].values()])
            w, h = np.ptp(P, axis=0)
            if best is None or max(w, h) < best[0]:
                best = (max(w, h), lay, tree)
    return V, faces, best[1], best[2], edges


def _unfold(V, faces, adj, tree):
    children = {}
    for a, b in tree:
        children.setdefault(a, []).append(b)
        children.setdefault(b, []).append(a)
    T = {0: (np.eye(2), np.zeros(2))}          # face -> (rotation, translation) local -> patron
    stack, seen = [0], {0}
    while stack:
        a = stack.pop()
        for b in children.get(a, []):
            if b in seen:
                continue
            e = next(e for n, e in adj[a] if n == b)
            pa = [T[a][0] @ _loc(V, faces[a], i) + T[a][1] for i in e]
            pb = [_loc(V, faces[b], i) for i in e]
            da, db = pa[1] - pa[0], pb[1] - pb[0]
            ang = np.arctan2(da[1], da[0]) - np.arctan2(db[1], db[0])
            Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            T[b] = (Rm, pa[0] - Rm @ pb[0])
            seen.add(b)
            stack.append(b)
    poly = {k: np.array([T[k][0] @ _loc(V, faces[k], i) + T[k][1] for i in faces[k]["v"]])
            for k in range(12)}
    # chevauchement : rasterisation grossière (0,2 mm)
    allp = np.concatenate(list(poly.values()))
    o = allp.min(axis=0) - 1
    size = (np.ptp(allp, axis=0) + 2) / 0.2
    acc = np.zeros((int(size[1]) + 1, int(size[0]) + 1), np.uint8)
    for p in poly.values():
        m = np.zeros_like(acc)
        cv2.fillPoly(m, [np.round((p - o) / 0.2).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        acc += m
    if acc.max() > 1:
        return None
    return {"T": T, "poly": poly}


def _loc(V, face, i):
    p = V[i] - face["c"]
    return np.array([p @ face["u"], p @ face["vv"]])


def net_page(edge, mlen):
    V, faces, lay, tree, edges = net_layout(edge)
    s = new_sheet()
    text(s, f"Patron du dodecaedre (arete {edge:g} mm) - prototype en carton 200-250 g/m2", 10, 12, 0.9)
    text(s, "Trait plein = decouper. Pointilles = plier (marqueurs a l'exterieur).", 10, 19, 0.8)
    text(s, "Languettes grises = coller a l'interieur de la face voisine. Face 11 = fixation.", 10, 25, 0.8)
    allp = np.concatenate(list(lay["poly"].values()))
    # patron "vu de l'extérieur" : y du patron vers le haut -> y de la feuille vers le bas
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    W = hi[0] - lo[0]
    rot = W > 190 and (hi[1] - lo[1]) < 190
    def to_page(p):
        q = np.array([p[0] - lo[0], hi[1] - p[1]])
        if rot:
            q = np.array([hi[1] - lo[1] - q[1], q[0]])
        return (12 + q[0], 38 + q[1])
    tree_edges = set()
    for a, b in tree:
        tree_edges.add(frozenset(set(faces[a]["v"]) & set(faces[b]["v"])))
    # languettes : sur chaque arête coupée, d'un seul côté (face de plus petit numéro)
    tab = min(6.0, 0.28 * edge)
    h, w = s.shape
    faces_mask = np.zeros((h, w), np.uint8)
    for k in range(12):
        cv2.fillPoly(faces_mask, [np.array([[px(x), px(y)] for x, y in
                                            (to_page(p) for p in lay["poly"][k])], np.int32)], 255)
    forbidden = cv2.dilate(faces_mask, np.ones((px(0.6), px(0.6)), np.uint8))
    for e, (k1, k2) in edges.items():
        if e in tree_edges:
            continue
        k = min(k1, k2)
        Rk, tk = lay["T"][k]
        a, b = (Rk @ _loc(V, faces[k], i) + tk for i in e)
        c = Rk @ np.zeros(2) + tk
        out = (a + b) / 2 - c
        out /= np.linalg.norm(out)
        d = (b - a) / np.linalg.norm(b - a)
        pts = [a, b, b + out * tab - d * tab * 0.8, a + out * tab + d * tab * 0.8]
        P = np.array([[px(x), px(y)] for x, y in (to_page(p) for p in pts)], np.int32)
        m = np.zeros_like(s)
        cv2.fillPoly(m, [P], 255)
        m[forbidden > 0] = 0                                    # jamais sur une face ...
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        forbidden = cv2.bitwise_or(forbidden, cv2.dilate(m, np.ones((px(0.6), px(0.6)), np.uint8)))
        yy, xx = np.nonzero(m)                                  # ... ni sur une autre languette
        keep = ((xx + yy) % 24) < 3                             # hachures (impression noir et blanc)
        s[yy[keep], xx[keep]] = 0
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(s, cnts, -1, 0, 3)
    for k in range(12):
        Rk, tk = lay["T"][k]
        poly = [to_page(p) for p in lay["poly"][k]]
        to_sheet = lambda p, Rk=Rk, tk=tk: to_page(Rk @ p + tk)
        draw_face(s, k, poly, to_sheet, faces[k], mlen, edge, outline=False)
        vs = faces[k]["v"]
        for a, b in zip(vs, np.roll(vs, -1)):
            pa, pb = to_page(Rk @ _loc(V, faces[k], a) + tk), to_page(Rk @ _loc(V, faces[k], b) + tk)
            if frozenset((a, b)) in tree_edges:
                dashed_poly(s, [pa, pb], closed=False)
            else:
                cv2.line(s, (px(pa[0]), px(pa[1])), (px(pb[0]), px(pb[1])), 0, 4)
    control_line(s, 10, 285)
    return s, lay, tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objet", choices=["sonde", "aiguille", "les-deux"], default="les-deux",
                    help="objet dont on imprime les marqueurs (par défaut les deux)")
    ap.add_argument("--arete", type=float, default=EDGE_MM, help="arête du dodécaèdre (mm)")
    ap.add_argument("--marqueur", type=float, default=None,
                    help="côté du marqueur (mm) ; par défaut le plus grand qui tient avec sa marge")
    ap.add_argument("--patron", action="store_true", help="ajouter une page de patron à plier")
    ap.add_argument("--marge", type=float, default=QUIET_MODULES,
                    help="marge blanche autour du marqueur, en cases (1 conseillé, 0,5 minimum)")
    args = ap.parse_args()
    edge = args.arete
    globals()["QUIET_MODULES"] = args.marge          # utilisé par le dessin des autocollants
    mmax = marker_len(edge, args.marge)
    mlen = mmax if args.marqueur is None else args.marqueur
    if mlen > mmax + 1e-9:
        raise SystemExit(f"Marqueur de {mlen} mm trop grand : {mmax} mm au maximum pour une arête de {edge} mm")
    # contrôle : aucun id partagé entre objets, ni avec la plaque, et tous dans le dictionnaire
    used = {}
    for name, (start, _) in OBJECTS.items():
        for i in range(start, start + N_FACES_MARKED):
            assert i < 50 and i not in PLATE_IDS and i not in used, f"id {i} en conflit"
            used[i] = name
    names = list(OBJECTS) if args.objet == "les-deux" else [args.objet]
    folder = os.path.dirname(os.path.abspath(__file__))
    print(f"Arête {edge:g} mm | marqueur {mlen:g} mm | diamètre (sommet à sommet) "
          f"{edge * np.sqrt(3) * PHI:.1f} mm")
    for name in names:
        start, filename = OBJECTS[name]
        globals()["IDS_START"], globals()["OBJECT_NAME"] = start, name
        pages = [sticker_page(edge, mlen)]
        if args.patron:
            pages.append(net_page(edge, mlen)[0])
        imgs = [Image.fromarray(p).convert("1") for p in pages]   # noir et blanc pur, sans JPEG
        out = os.path.join(folder, filename)
        imgs[0].save(out, save_all=True, append_images=imgs[1:], resolution=DPI)
        print(f"-> {out}  ({name} : ids {start}-{start + N_FACES_MARKED - 1})")
    print(f"À reporter dans le suivi : DODECA_EDGE = {edge / 1000:.4f}, DODECA_MARKER_LEN = {mlen / 1000:.4f}, "
          f"ids sonde {OBJECTS['sonde'][0]}, aiguille {OBJECTS['aiguille'][0]}")


if __name__ == "__main__":
    main()
