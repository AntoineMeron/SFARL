# Support rigide des deux caméras stéréo

Une seule pièce imprimée qui tient les deux caméras à 150 mm l'une de l'autre, tournées de
16,7° vers l'intérieur (axes qui se croisent à 250 mm). C'est ce qui garantit que la
calibration stéréo reste valable : seule la position RELATIVE des caméras compte,
l'inclinaison de l'ensemble (trépied, cale, carton) n'a aucune importance.

| Fichier | Rôle |
|---|---|
| `SupportCameras/SupportCameras.py` | Script Fusion 360 (paramètres en tête de fichier) |
| `support_stereo.stl` / `.step` | Support prêt à imprimer (STL) ou à modifier (STEP) |
| `gabarit_camera.stl` | Plaque d'essai (10 min) pour vérifier le montage sur la vraie caméra |
| `outils/export_cadquery.py` | Régénère les STL/STEP sans Fusion (`pip install cadquery`) |
| `outils/test_noyau_fusion.py` | Vérifie que le script Fusion donne exactement le même solide |

**Fusion 360** : Utilitaires > Compléments (Shift+S) > Scripts > « + » > script depuis
l'appareil > dossier `SupportCameras` > Exécuter (dans un nouveau design). Puis clic droit
sur le corps > Enregistrer au format maillage (3MF).

**Impression (Bambu Lab, plateau 256 mm)** : PETG (ou PLA), couche 0,2 mm, 4 parois,
remplissage 40 % gyroïde, **sans supports**, posé tel quel (semelle sur le plateau).
Encombrement 215 x 67 x 50 mm : ne rentre pas sur une A1 mini (180 mm).

**Montage** : 8 vis M2 x 8 (autotaraudeuses) pour les cartes, objectif vers l'avant,
connecteur et câble passés par la fenêtre ; câble serré par un collier dans les deux fentes
de la semelle arrière. Fixation : vis de trépied 1/4" (écrou 1/4" inséré par le dessus du
bloc central) ou 4 vis Ø4 sur une planche.
