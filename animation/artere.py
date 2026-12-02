import cv2
import numpy as np
import math


class Artere:
    def __init__(self, rayon_recherche=70, amplitude=4.5, bpm=70, marge_seuil=20):
        self.centre = None
        self.rayon_recherche = rayon_recherche
        self.amplitude = amplitude
        self.bpm = bpm
        self.marge_seuil = marge_seuil
        
        self.ellipse = None
        self.champ_x = None
        self.champ_y = None

    def definir_centre(self, x, y, frame_originale):
        hauteur, largeur = frame_originale.shape[:2]
        gray = cv2.cvtColor(frame_originale, cv2.COLOR_BGR2GRAY)

        # 1. Extraction de la zone autour du clic
        x1 = max(0, x - self.rayon_recherche)
        y1 = max(0, y - self.rayon_recherche)
        x2 = min(largeur, x + self.rayon_recherche)
        y2 = min(hauteur, y + self.rayon_recherche)
        roi = gray[y1:y2, x1:x2]

        # 2. Lissage pour réduire le bruit échographique
        roi_lisse = cv2.GaussianBlur(roi, (9, 9), 0)

        # 3. Seuillage d'Otsu + marge pour inclure les zones légèrement éclaircies
        seuil_otsu, _ = cv2.threshold(roi_lisse, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        seuil_ajuste = min(255, seuil_otsu + self.marge_seuil)
        _, binaire = cv2.threshold(roi_lisse, seuil_ajuste, 255, cv2.THRESH_BINARY_INV)

        # 4. Nettoyage morphologique
        noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binaire = cv2.morphologyEx(binaire, cv2.MORPH_CLOSE, noyau)
        binaire = cv2.morphologyEx(binaire, cv2.MORPH_OPEN, noyau)

        # 5. Recherche du contour contenant le clic
        contours, _ = cv2.findContours(binaire, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clic_local = (x - x1, y - y1)
        contour_artere = None

        for cnt in contours:
            if cv2.pointPolygonTest(cnt, clic_local, False) >= 0 and len(cnt) >= 5:
                contour_artere = cnt
                break

        # 6. Ajustement de l'ellipse
        if contour_artere is not None:
            (ex, ey), (axe_w, axe_h), angle = cv2.fitEllipse(contour_artere)
            cx, cy = ex + x1, ey + y1
            self.centre = (int(cx), int(cy))
            self.ellipse = ((cx, cy), (axe_w, axe_h), angle)
        else:
            print("[INFO] Contour précis non trouvé, utilisation d'un cercle par défaut.")
            self.centre = (x, y)
            self.ellipse = ((float(x), float(y)), (50.0, 50.0), 0.0)

        # 7. Précalcul du champ de battement
        self._precalculer_champ_battement(hauteur, largeur)

    def _precalculer_champ_battement(self, hauteur, largeur):
        (cx, cy), (axe_w, axe_h), angle_deg = self.ellipse
        a = max(axe_w / 2.0, 5.0)
        b = max(axe_h / 2.0, 5.0)
        theta = math.radians(angle_deg)

        grille_x, grille_y = np.meshgrid(
            np.arange(largeur, dtype=np.float32),
            np.arange(hauteur, dtype=np.float32)
        )
        dx = grille_x - cx
        dy = grille_y - cy

        cos_t, sin_t = math.cos(theta), math.sin(theta)
        u = dx * cos_t + dy * sin_t
        v = -dx * sin_t + dy * cos_t

        r_norm = np.sqrt((u / a) ** 2 + (v / b) ** 2)

        poids = np.where(
            r_norm <= 1.0,
            r_norm,
            np.exp(-((r_norm - 1.0) ** 2) / (2 * 0.6 ** 2))
        )

        dist = np.sqrt(dx ** 2 + dy ** 2) + 1e-5
        self.champ_x = (dx / dist) * poids
        self.champ_y = (dy / dist) * poids

    def appliquer_battement(self, temps, grille_x_base, grille_y_base, grille_x_mod, grille_y_mod):
        if self.centre is None or self.champ_x is None:
            return grille_x_mod, grille_y_mod

        frequence = self.bpm / 60.0
        phase = (temps * frequence) % 1.0

        if phase < 0.2:
            impulsion = math.sin((phase / 0.2) * (math.pi / 2))
        elif phase < 0.55:
            impulsion = math.cos(((phase - 0.2) / 0.35) * (math.pi / 2))
        else:
            impulsion = 0.0

        facteur = impulsion * self.amplitude
        return grille_x_mod - (self.champ_x * facteur), grille_y_mod - (self.champ_y * facteur)