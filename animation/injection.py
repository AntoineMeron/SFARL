import cv2
import numpy as np


class Injection:
    def __init__(self, rayon_max=200, pas_dose=20):
        self.centre = None
        self.rayon_max = rayon_max
        self.pas_dose = pas_dose      # Quantité ajoutée à chaque appui sur 'i'
        self.rayon_cible = 0.0        # Volume demandé
        self.rayon_actuel = 0.0       # Volume affiché (transition fluide)
        self.en_cours = False
        self.carte_resistance = None
        self.tissu_libre = None

    def definir_centre(self, x, y):
        # Verrouille la position dès que l'injection a commencé
        if not self.en_cours:
            self.centre = (x, y)

    def ajouter_dose(self):
        if self.centre is not None:
            self.en_cours = True
            self.rayon_cible = min(self.rayon_cible + self.pas_dose, self.rayon_max)

    def retirer_dose(self):
        if self.en_cours:
            self.rayon_cible = max(self.rayon_cible - self.pas_dose, 0.0)

    def preparer_carte_resistance(self, frame_originale):
        gray = cv2.cvtColor(frame_originale, cv2.COLOR_BGR2GRAY)
        
        # Lissage léger pour éviter que des points blancs isolés (bruit) ne comptent comme des murs
        gray_lisse = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # 1. On récupère tous les pixels qui ne sont pas du fond noir pur
        pixels_utiles = gray_lisse[gray_lisse > 5]
        
        # 2. Seuil des 10% les plus clairs (= 90e percentile)
        if len(pixels_utiles) > 0:
            seuil_mur = np.percentile(pixels_utiles, 90)
        else:
            seuil_mur = 200
            
        # Tout ce qui est dans les 10% les plus clairs devient un mur (1 = mur, 0 = libre)
        parois = (gray_lisse >= seuil_mur).astype(np.uint8)
        self.tissu_libre = (1 - parois).astype(np.uint8)
        
        # Carte de résistance pour l'hydrodissection (les zones claires résistent plus)
        if seuil_mur > 0:
            intensite_norm = np.clip(gray_lisse / seuil_mur, 0.0, 1.0)
        else:
            intensite_norm = np.zeros_like(gray_lisse, dtype=np.float32)
            
        self.carte_resistance = np.clip(1.0 - (intensite_norm * 0.9), 0.1, 1.0)
        print(f"[MURS] Seuil des 10% les plus clairs : {seuil_mur:.1f} / 255")

    def appliquer_effet(self, temps, frame, grille_x_base, grille_y_base, grille_x_mod, grille_y_mod):
        if not self.en_cours or self.centre is None:
            return frame, grille_x_mod, grille_y_mod
        
        if self.carte_resistance is None:
            self.preparer_carte_resistance(frame)

        # Transition fluide vers la quantité demandée (effet piston progressif)
        self.rayon_actuel += (self.rayon_cible - self.rayon_actuel) * 0.08
        rayon_actuel = self.rayon_actuel
        
        if rayon_actuel < 1:
            return frame, grille_x_mod, grille_y_mod

        hauteur, largeur = frame.shape[:2]
        cx, cy = self.centre
        
        # --- 1. FORME ELLIPTIQUE ORGANIQUE BLOQUÉE PAR LES PAROIS ---
        dist_x = grille_x_base - cx
        dist_y = grille_y_base - cy
        
        # Vraie distance euclidienne elliptique (pas d'effet losange)
        distance_elliptique = np.sqrt(dist_x**2 + (dist_y * 1.6)**2)
        masque_liquide = distance_elliptique < rayon_actuel
        
        # Le liquide glisse au contact des parois mais ne les traverse pas
        zone_candidate = (masque_liquide & (self.tissu_libre > 0)).astype(np.uint8)
        
        # On garde uniquement la poche connectée au point d'injection (cx, cy)
        num_labels, labels = cv2.connectedComponents(zone_candidate)
        label_centre = labels[int(cy), int(cx)]
        
        if label_centre > 0:
            masque_final = (labels == label_centre).astype(np.uint8) * 255
        else:
            # Secours si le clic est tombé pile sur un mur
            masque_final = (distance_elliptique < min(rayon_actuel, 15)).astype(np.uint8) * 255

        # Flou doux pour fondre les bords naturellement
        masque_visuel = cv2.GaussianBlur(masque_final, (17, 17), 0)
        
        # Assombrissement propre en float32 (sans inversion de couleur)
        alpha = (masque_visuel.astype(np.float32) / 255.0) * 0.85
        frame_float = frame.astype(np.float32)
        for c in range(3):
            frame_float[:, :, c] = frame_float[:, :, c] * (1.0 - alpha)
        frame = np.clip(frame_float, 0, 255).astype(np.uint8)
            
        # --- 2. HYDRODISSECTION (Repoussement des tissus) ---
        sigma = rayon_actuel * 0.5
        force_gaussienne = np.exp(-(distance_elliptique**2) / (2 * sigma**2)) * (rayon_actuel * 0.35)
        force_ponderee = force_gaussienne * self.carte_resistance
        
        decalage_x = (dist_x / (distance_elliptique + 0.1)) * force_ponderee
        decalage_y = (dist_y / (distance_elliptique + 0.1)) * force_ponderee
        
        return frame, grille_x_mod - decalage_x, grille_y_mod - decalage_y