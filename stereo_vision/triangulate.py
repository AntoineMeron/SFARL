import cv2
import numpy as np

# Dimensions des coins intérieurs du damier (Largeur, Hauteur)
CHECKERBOARD = (7, 6)

# Chargement de la calibration stéréo
params = np.load("stereo_params.npz")

P1 = params["P1"]
P2 = params["P2"]
map1x = params["map1x"]
map1y = params["map1y"]
map2x = params["map2x"]
map2y = params["map2y"]

# Ouverture des caméras avec backend DirectShow
cap_left = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap_right = cv2.VideoCapture(2, cv2.CAP_DSHOW)

# Configuration MJPEG
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
cap_left.set(cv2.CAP_PROP_FOURCC, fourcc)
cap_right.set(cv2.CAP_PROP_FOURCC, fourcc)

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Coin du damier à trianguler (index de 0 à 39 pour un damier 8x5)
corner_index = 20

while True:
    ret1, frame_left = cap_left.read()
    ret2, frame_right = cap_right.read()

    if not ret1 or not ret2:
        print(f"Erreur flux vidéo -> Gauche: {ret1}, Droite: {ret2}")
        break

    # 1. Rectification des images
    left = cv2.remap(frame_left, map1x, map1y, cv2.INTER_LINEAR)
    right = cv2.remap(frame_right, map2x, map2y, cv2.INTER_LINEAR)

    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    # 2. Détection du damier
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ret_left, corners_left = cv2.findChessboardCorners(gray_left, CHECKERBOARD, flags)
    ret_right, corners_right = cv2.findChessboardCorners(gray_right, CHECKERBOARD, flags)

    if ret_left and ret_right:
        # Précision sub-pixel
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
        corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)

        # Extraction sécurisée des coordonnées (x, y) du coin choisi
        pt_left = corners_left.reshape(-1, 2)[corner_index]   # Format Array [x, y]
        pt_right = corners_right.reshape(-1, 2)[corner_index] # Format Array [x, y]

        # Formatting pour cv2.triangulatePoints (Matrice 2x1 float32)
        p_left_32f = np.array(pt_left, dtype=np.float32).reshape(2, 1)
        p_right_32f = np.array(pt_right, dtype=np.float32).reshape(2, 1)

        # 3. Triangulation 3D
        points_4D = cv2.triangulatePoints(P1, P2, p_left_32f, p_right_32f)

        # Conversion des coordonnées homogènes [X, Y, Z, W] -> Cartésiennes [X, Y, Z]
        point_3D = points_4D[:3] / points_4D[3]
        X, Y, Z = point_3D.flatten()

        # Affichage console
        print(f"Coordonnees 3D coin [{corner_index}] -> X = {X:.1f} mm | Y = {Y:.1f} mm | Z = {Z:.1f} mm")

        # Dessin du point sélectionné sur les images
        ix_l, iy_l = int(pt_left[0]), int(pt_left[1])
        ix_r, iy_r = int(pt_right[0]), int(pt_right[1])
        cv2.circle(left, (ix_l, iy_l), 8, (0, 0, 255), -1)
        cv2.circle(right, (ix_r, iy_r), 8, (0, 0, 255), -1)

        # Incrustation des coordonnées 3D sur le flux vidéo
        coord_text = f"X: {X:.0f}mm Y: {Y:.0f}mm Z: {Z:.0f}mm"
        cv2.putText(left, coord_text, (ix_l + 15, iy_l), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    else:
        cv2.putText(left, "Mire non detectee", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # 4. Prévisualisation à l'échelle pour affichage côte à côte sans débordement
    preview_height = 480
    aspect_l = left.shape[1] / left.shape[0]
    aspect_r = right.shape[1] / right.shape[0]

    prev_left = cv2.resize(left, (int(preview_height * aspect_l), preview_height))
    prev_right = cv2.resize(right, (int(preview_height * aspect_r), preview_height))

    combined = cv2.hconcat([prev_left, prev_right])
    cv2.imshow("Reconstruction stereo - Triangulation 3D", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()