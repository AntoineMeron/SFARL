import numpy as np
import math

class Tissus:
    def __init__(self, hauteur, largeur):
        self.hauteur = hauteur
        # Le gradient crée un mouvement plus fort en profondeur qu'en surface
        self.gradient = (np.arange(hauteur).astype(np.float32) / hauteur)[:, None]

    def appliquer_respiration(self, temps, grille_y_mod):
        decalage = math.sin(temps * 1.5) * 5 * self.gradient
        return grille_y_mod + decalage