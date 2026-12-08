"""
Support RIGIDE pour les deux caméras stéréo (projet SFARL) - script Fusion 360.

Utilisation dans Fusion :
  Utilitaires > Compléments (Shift+S) > onglet Scripts > « + » > « Script ou complément
  depuis l'appareil » > choisir le dossier SupportCameras, puis « Exécuter ».
  Le support apparaît comme un corps « Support stereo ». Clic droit sur le corps >
  « Enregistrer au format maillage » (3MF ou STL) pour Bambu Studio.

Pour modifier une cote : changer la valeur dans PARAMÈTRES ci-dessous, puis relancer le
script dans un nouveau design (Fichier > Nouveau design).

Conception :
  - une semelle + une poutre arrière (profil en L) qui relie les deux caméras : c'est la
    pièce qui garantit que les caméras ne bougent pas l'une par rapport à l'autre ;
  - chaque caméra est VISSÉE (4 vis M2) sur une plaque tournée vers l'intérieur pour que
    les deux axes se croisent à DISTANCE_CONVERGENCE ;
  - une fenêtre derrière chaque carte laisse passer les composants et le câble, qui est
    ensuite serré par un collier (fentes dans la semelle arrière) pour qu'il ne tire pas
    sur la caméra ;
  - fixation : écrou 1/4" de trépied sous le centre, et 4 trous Ø4,5 pour visser sur une
    planche. L'inclinaison globale (~45° vers le fantôme) peut se régler par le trépied ou
    une cale : elle n'influence PAS la calibration stéréo, seule la position relative des
    deux caméras compte.

Orientation d'impression : telle quelle (semelle sur le plateau), sans supports.
"""

import math

# =============================== PARAMÈTRES (mm, degrés) ===============================
ECART_CAMERAS = 150.0          # distance entre les centres des deux caméras
DISTANCE_CONVERGENCE = 250.0   # les deux axes se croisent à cette distance (0 = parallèles)

# Cartes caméra. FIT0729 (plan DFRobot) : carte 38 x 38 x 1,6 mm, 4 trous Ø2 à 34 mm
# d'entraxe, objectif 4,7 mm devant, connecteur 4 broches 6,6 mm DERRIÈRE la carte,
# centré, à ~12-15 mm sous le centre -> d'où la fenêtre plus haute que large.
# Quand la global shutter arrive : mettre ses cotes dans CAMERA_GAUCHE.
CAMERA_GAUCHE = dict(carte=38.0, entraxe_x=34.0, entraxe_z=34.0)
CAMERA_DROITE = dict(carte=38.0, entraxe_x=34.0, entraxe_z=34.0)
DIAM_TROU_VIS = 1.8            # 1,8 = vis M2 autotaraudeuse dans le plastique ; 2,4 = vis + écrou
DIAM_PLOT = 5.5                # plots sur lesquels repose la carte
HAUTEUR_PLOT = 4.0             # espace entre la plaque et la carte
FENETRE_LARGEUR = 26.0         # ouverture derrière la carte (composants, connecteur, câble)
FENETRE_HAUTEUR = 33.0         # doit dépasser le connecteur (jusqu'à 15,3 mm du centre)

# Structure
EPAISSEUR_SEMELLE = 6.0
EPAISSEUR_POUTRE = 8.0
PROFONDEUR_BLOC = 30.0         # profondeur des blocs qui portent les caméras
DEBORD_ARRIERE = 18.0          # semelle derrière la poutre (colliers de câble)

# Fixations
ECROU_TREPIED = True           # écrou 1/4"-20 (filetage standard des trépieds photo)
ECROU_SUR_PLATS = 11.4         # 7/16" + jeu
ECROU_EPAISSEUR = 6.0
DIAM_VIS_TREPIED = 6.8
DIAM_TROU_FIXATION = 4.5       # 4 trous pour visser sur une planche (vis Ø4)

# Gabarit d'essai : True = imprime seulement UNE plaque avec ses 4 plots (10 min) pour
# vérifier les trous sur la vraie caméra avant de lancer le support complet.
GABARIT_SEUL = False
# =======================================================================================


def construire(K):
    """Géométrie du support (en mm), construite avec le noyau K (Fusion ou CadQuery)."""
    cams = (CAMERA_GAUCHE, CAMERA_DROITE)
    plaque = max(c["carte"] for c in cams) + 6.0                 # côté de la plaque caméra
    th = math.degrees(math.atan2(ECART_CAMERAS / 2, DISTANCE_CONVERGENCE)) \
        if DISTANCE_CONVERGENCE > 0 else 0.0
    s, c = math.sin(math.radians(th)), math.cos(math.radians(th))
    zc = EPAISSEUR_SEMELLE + plaque / 2                           # hauteur des centres caméra

    def plots_et_trous(cam, solide, origine):
        """Ajoute les 4 plots et perce les 4 trous (repère local de la caméra)."""
        ex, ez = cam["entraxe_x"] / 2, cam["entraxe_z"] / 2
        for sx in (-1, 1):
            for sz in (-1, 1):
                p = (sx * ex, 0.0, sz * ez)
                solide = K.fuse(solide, origine(K.cyl(p, (0, 1, 0), DIAM_PLOT / 2, HAUTEUR_PLOT)))
        for sx in (-1, 1):
            for sz in (-1, 1):
                p = (sx * ex, HAUTEUR_PLOT + 1.0, sz * ez)
                solide = K.cut(solide, origine(K.cyl(p, (0, -1, 0), DIAM_TROU_VIS / 2,
                                                     HAUTEUR_PLOT + 13.0)))
        return solide

    if GABARIT_SEUL:
        cam = CAMERA_GAUCHE
        g = K.box(-plaque / 2, plaque / 2, -4.0, 0.0, -plaque / 2, plaque / 2)
        g = plots_et_trous(cam, g, lambda x: x)
        g = K.cut(g, K.box(-FENETRE_LARGEUR / 2, FENETRE_LARGEUR / 2, -10, 1,
                           -FENETRE_HAUTEUR / 2, FENETRE_HAUTEUR / 2))
        # posé à plat pour l'impression : la face arrière de la plaque sur le plateau
        return K.place(K.rot_x(g, 90.0), 0.0, (0.0, 0.0, 4.0))

    y_arr = -PROFONDEUR_BLOC * c                                  # face arrière de la poutre
    y_av = (plaque / 2) * s + HAUTEUR_PLOT + 10.0                 # bord avant de la semelle
    # coin arrière extérieur des blocs caméra, coupés au ras de la poutre
    demi_long = ECART_CAMERAS / 2 + (plaque / 2) * c \
        + (PROFONDEUR_BLOC * c + (plaque / 2) * s) / c * s + 1.0

    # semelle + poutre (profil en L)
    corps = K.box(-demi_long, demi_long, y_arr - DEBORD_ARRIERE, y_av, 0.0, EPAISSEUR_SEMELLE)
    corps = K.fuse(corps, K.box(-demi_long, demi_long, y_arr, y_arr + EPAISSEUR_POUTRE,
                                0.0, EPAISSEUR_SEMELLE + plaque))

    fenetres = []
    for cote, cam in ((-1, CAMERA_GAUCHE), (1, CAMERA_DROITE)):
        angle = cote * th           # gauche (cote=-1) tournée vers +x, droite vers -x
        xc = cote * ECART_CAMERAS / 2

        def origine(solide, angle=angle, xc=xc):
            return K.place(solide, angle, (xc, 0.0, zc))

        bloc = origine(K.box(-plaque / 2, plaque / 2, -PROFONDEUR_BLOC - 20, 0.0,
                             -plaque / 2, plaque / 2))
        # ne garder que la partie devant la face arrière de la poutre
        bloc = K.cut(bloc, K.box(-500, 500, -500, y_arr, EPAISSEUR_SEMELLE, 500))
        bloc = plots_et_trous(cam, bloc, origine)
        corps = K.fuse(corps, bloc)
        fenetres.append(origine(K.box(-FENETRE_LARGEUR / 2, FENETRE_LARGEUR / 2,
                                      -PROFONDEUR_BLOC - 60, 1.0,
                                      -FENETRE_HAUTEUR / 2, FENETRE_HAUTEUR / 2)))

        # fentes pour collier de câble, derrière la sortie de la fenêtre
        ys = y_arr - DEBORD_ARRIERE / 2
        xs = xc - cote * ys * s / c                               # sur l'axe de la caméra
        for dx in (-7.0, 7.0):
            corps = K.cut(corps, K.box(xs + dx - 1.25, xs + dx + 1.25, ys - 2.5, ys + 2.5,
                                       -1.0, EPAISSEUR_SEMELLE + 1.0))

    for f in fenetres:
        corps = K.cut(corps, f)

    # trous de fixation sur planche
    for x in (-35.0, 35.0):
        for y in ((y_arr + EPAISSEUR_POUTRE + y_av) / 2, y_arr - DEBORD_ARRIERE / 2):
            corps = K.cut(corps, K.cyl((x, y, -1.0), (0, 0, 1), DIAM_TROU_FIXATION / 2,
                                       EPAISSEUR_SEMELLE + 2.0))

    # bloc central avec écrou de trépied 1/4" (inséré par le dessus, vis par dessous)
    if ECROU_TREPIED:
        h_bloc = 2.5 + ECROU_EPAISSEUR + 5.0
        yb = (y_arr + EPAISSEUR_POUTRE + y_av) / 2
        corps = K.fuse(corps, K.box(-16.0, 16.0, y_arr, y_av - 4.0, 0.0, h_bloc))
        corps = K.cut(corps, K.cyl((0.0, yb, -1.0), (0, 0, 1), DIAM_VIS_TREPIED / 2, h_bloc + 2))
        corps = K.cut(corps, K.hexa((0.0, yb), ECROU_SUR_PLATS, 2.5, h_bloc + 1.0))
    return corps


# ------------------------------- noyau Fusion 360 -------------------------------------
try:
    import adsk.core
    import adsk.fusion
    import traceback
except ImportError:            # hors de Fusion (tests, export STL avec CadQuery)
    adsk = None


class NoyauFusion:
    """Solides temporaires (TemporaryBRepManager). Fusion travaille en cm : conversion ici."""

    def __init__(self):
        self.m = adsk.fusion.TemporaryBRepManager.get()

    @staticmethod
    def _p(x, y, z):
        return adsk.core.Point3D.create(x / 10.0, y / 10.0, z / 10.0)

    def _boite(self, cx, cy, cz, lx, ly, lz, angle_deg=0.0):
        a = math.radians(angle_deg)
        obb = adsk.core.OrientedBoundingBox3D.create(
            self._p(cx, cy, cz),
            adsk.core.Vector3D.create(math.cos(a), math.sin(a), 0.0),
            adsk.core.Vector3D.create(-math.sin(a), math.cos(a), 0.0),
            lx / 10.0, ly / 10.0, lz / 10.0)
        return self.m.createBox(obb)

    def box(self, x0, x1, y0, y1, z0, z1):
        return self._boite((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2,
                           x1 - x0, y1 - y0, z1 - z0)

    def cyl(self, p, d, r, length):
        q = (p[0] + d[0] * length, p[1] + d[1] * length, p[2] + d[2] * length)
        return self.m.createCylinderOrCone(self._p(*p), r / 10.0, self._p(*q), r / 10.0)

    def hexa(self, centre, sur_plats, z0, z1):
        h = None
        for a in (0.0, 60.0, 120.0):
            b = self._boite(centre[0], centre[1], (z0 + z1) / 2, sur_plats * 2, sur_plats,
                            z1 - z0, a)
            h = b if h is None else self._op(h, b, adsk.fusion.BooleanTypes.IntersectionBooleanType)
        return h

    def _op(self, a, b, kind):
        r = self.m.copy(a)
        self.m.booleanOperation(r, b, kind)
        return r

    def fuse(self, a, b):
        return self._op(a, b, adsk.fusion.BooleanTypes.UnionBooleanType)

    def cut(self, a, b):
        return self._op(a, b, adsk.fusion.BooleanTypes.DifferenceBooleanType)

    def _transform(self, solide, mat):
        r = self.m.copy(solide)
        self.m.transform(r, mat)
        return r

    def place(self, solide, angle_z_deg, t):
        """Rotation autour de Z (origine), puis translation t."""
        mat = adsk.core.Matrix3D.create()
        mat.setToRotation(math.radians(angle_z_deg), adsk.core.Vector3D.create(0, 0, 1),
                          adsk.core.Point3D.create(0, 0, 0))
        mat.translation = adsk.core.Vector3D.create(t[0] / 10.0, t[1] / 10.0, t[2] / 10.0)
        return self._transform(solide, mat)

    def rot_x(self, solide, angle_deg):
        mat = adsk.core.Matrix3D.create()
        mat.setToRotation(math.radians(angle_deg), adsk.core.Vector3D.create(1, 0, 0),
                          adsk.core.Point3D.create(0, 0, 0))
        return self._transform(solide, mat)


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox("Ouvrir un design (Fichier > Nouveau design) puis relancer le script.")
            return
        solide = construire(NoyauFusion())
        comp = design.rootComponent
        if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
            base = comp.features.baseFeatures.add()
            base.startEdit()
            corps = comp.bRepBodies.add(solide, base)
            base.finishEdit()
        else:
            corps = comp.bRepBodies.add(solide)
        nom = "Gabarit camera" if GABARIT_SEUL else "Support stereo"
        if corps:
            corps.name = nom
        app.activeViewport.fit()
        ui.messageBox(f"{nom} créé.\nClic droit sur le corps > Enregistrer au format maillage "
                      "(3MF) pour Bambu Studio.")
    except Exception:
        if ui:
            ui.messageBox("Erreur :\n{}".format(traceback.format_exc()))
