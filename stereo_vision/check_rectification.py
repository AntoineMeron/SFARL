import cv2
import numpy as np

# Chargement des paramètres de calibration stéréo
params = np.load("stereo_params.npz")

# 1. Utilisation du backend DirectShow (CAP_DSHOW) pour autoriser les 2 flux sous Windows
INDEX_LEFT = 1
INDEX_RIGHT = 2

cap_left = cv2.VideoCapture(INDEX_LEFT, cv2.CAP_DSHOW)
cap_right = cv2.VideoCapture(INDEX_RIGHT, cv2.CAP_DSHOW)

# 2. Définition du codec MJPEG (évite les conflits de bande passante USB)
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
cap_left.set(cv2.CAP_PROP_FOURCC, fourcc)
cap_right.set(cv2.CAP_PROP_FOURCC, fourcc)

# Dimensions souhaitées
WIDTH = 1920
HEIGHT = 1080
cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

while True:
    ret1, frame_left = cap_left.read()
    ret2, frame_right = cap_right.read()

    if not ret1 or not ret2:
        print(f"Erreur de lecture caméra -> Gauche: {ret1}, Droite: {ret2}")
        break

    # Rectification des images via les cartes de rectification (remap)
    rectified_left = cv2.remap(
        frame_left,
        params["map1x"],
        params["map1y"],
        cv2.INTER_LINEAR
    )

    rectified_right = cv2.remap(
        frame_right,
        params["map2x"],
        params["map2y"],
        cv2.INTER_LINEAR
    )

    # 3. Redimensionnement de prévisualisation (garantit une hauteur identique)
    preview_height = 480
    aspect_left = rectified_left.shape[1] / rectified_left.shape[0]
    aspect_right = rectified_right.shape[1] / rectified_right.shape[0]

    preview_left = cv2.resize(rectified_left, (int(preview_height * aspect_left), preview_height))
    preview_right = cv2.resize(rectified_right, (int(preview_height * aspect_right), preview_height))

    # Concaténation côte à côte
    combined = cv2.hconcat([preview_left, preview_right])

    # Lignes horizontales vertes de référence pour valider l'alignement épipolaire
    for y in range(0, combined.shape[0], 30):
        cv2.line(
            combined,
            (0, y),
            (combined.shape[1], y),
            (0, 255, 0),
            1
        )

    cv2.imshow("Rectification stereo", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()