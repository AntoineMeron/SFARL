import cv2
import numpy as np
import time

class Aiguille:
    def __init__(self, point_entree=(0, 60), duree_trajet=3.0, thickness=3):
        self.point_entree = point_entree
        self.cible = None
        self.duree_trajet = duree_trajet
        self.debut_mouvement = 0
        self.progression = 0.0
        self.thickness = thickness

    def definir_cible(self, x, y):
        self.cible = (x, y)
        self.debut_mouvement = time.time()
        self.progression = 0.0

    def appliquer_effet(self, temps, frame):
        if self.cible is None:
            return frame
        
        # 1. Calcul de l'avancement dans le temps
        if self.progression < 1.0:
            temps_ecoule = temps - self.debut_mouvement
            self.progression = min(temps_ecoule / self.duree_trajet, 1.0)
            
        x_actuel = self.point_entree[0] + (self.cible[0] - self.point_entree[0]) * self.progression
        y_actuel = self.point_entree[1] + (self.cible[1] - self.point_entree[1]) * self.progression
        
        pt_entree = (int(self.point_entree[0]), int(self.point_entree[1]))
        pt_pointe = (int(x_actuel), int(y_actuel))
        
        if pt_entree == pt_pointe:
            return frame

        # 2. Rendu réaliste de l'aiguille (Votre script)
        needle_layer = np.zeros_like(frame, dtype=np.float32)
        
        # Trait principal et réverbération
        cv2.line(needle_layer, pt_entree, pt_pointe, (255, 255, 255), self.thickness)
        offset = 4
        cv2.line(needle_layer, (pt_entree[0], pt_entree[1] + offset), 
                 (pt_pointe[0], pt_pointe[1] + offset), (80, 80, 80), max(1, self.thickness - 1))

        # Bruit (Speckle)
        noise = np.random.normal(0.6, 0.4, needle_layer.shape).astype(np.float32)
        textured_needle = needle_layer * noise
        blurred_needle = cv2.GaussianBlur(textured_needle, (5, 5), 0)

        # Fusion
        result = cv2.add(frame.astype(np.float32), blurred_needle)
        return np.clip(result, 0, 255).astype(np.uint8)