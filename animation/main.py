import cv2
import numpy as np
import time

from tissus import Tissus
from artere import Artere
from injection import Injection
from aiguille import Aiguille

chemin_image = "/Users/poxisxd/Documents/ENSTA/2ASOIA/Projet_SFALR/ANIMATION/9_98 copie.tif"
frame_originale = cv2.imread(chemin_image, cv2.IMREAD_COLOR)

if frame_originale is None:
    print("Erreur : Image introuvable.")
    exit()

hauteur, largeur = frame_originale.shape[:2]
grille_x_base, grille_y_base = np.meshgrid(np.arange(largeur), np.arange(hauteur))
grille_x_base = grille_x_base.astype(np.float32)
grille_y_base = grille_y_base.astype(np.float32)

tissus = Tissus(hauteur, largeur)
artere = Artere(rayon_recherche=70, amplitude=4.5, bpm=70, marge_seuil=20)
injection = Injection(rayon_max=160, pas_dose=40)
aiguille = Aiguille(point_entree=(0, 60), duree_trajet=3.0)

def clic_souris(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if artere.centre is None:
            artere.definir_centre(x, y, frame_originale)
            print(f"[DANGER] Artère verrouillée : {artere.centre}")
        elif not injection.en_cours:
            injection.definir_centre(x, y)
            aiguille.definir_cible(x, y)
            print(f"[CIBLE] Zone d'injection définie : {x, y}")
        else:
            print("[INFO] Injection en cours : position verrouillée (appuie sur 'r' pour réinitialiser).")

cv2.namedWindow('Simulateur ALR')
cv2.setMouseCallback('Simulateur ALR', clic_souris)

print("1er clic : Artère | 2ème clic : Cible | 'i' : +Fluide | 'u' : -Fluide | 'r' : Reset | 'q' : Quitter")

while True:
    temps = time.time()
    frame_travail = frame_originale.copy()
    
    grille_x_mod = np.copy(grille_x_base)
    grille_y_mod = np.copy(grille_y_base)
    
    grille_y_mod = tissus.appliquer_respiration(temps, grille_y_mod)
    grille_x_mod, grille_y_mod = artere.appliquer_battement(temps, grille_x_base, grille_y_base, grille_x_mod, grille_y_mod)
    frame_travail, grille_x_mod, grille_y_mod = injection.appliquer_effet(temps, frame_travail, grille_x_base, grille_y_base, grille_x_mod, grille_y_mod)
    
    frame_finale = cv2.remap(frame_travail, grille_x_mod.astype(np.float32), grille_y_mod.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frame_finale = aiguille.appliquer_effet(temps, frame_finale)
    
    cv2.imshow('Simulateur ALR', frame_finale)
    
    touche = cv2.waitKey(33) & 0xFF
    if touche == ord('q'):
        break
    elif touche == ord('i') or touche == ord('I'):
        if injection.centre is not None:
            injection.ajouter_dose()
            print(f"[INJECTION] Volume : {int(injection.rayon_cible)} / {injection.rayon_max}")
    elif touche == ord('u') or touche == ord('U'):
        injection.retirer_dose()
        print(f"[ASPIRATION] Volume : {int(injection.rayon_cible)} / {injection.rayon_max}")
    elif touche == ord('r') or touche == ord('R'):
        injection = Injection(rayon_max=200, pas_dose=20)
        print("[RESET] Injection réinitialisée, tu peux choisir une nouvelle cible.")

cv2.destroyAllWindows()