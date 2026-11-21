import cv2
import numpy as np

from camera_settings import open_pair, read_pair

# Chargement des paramètres de calibration stéréo
params = np.load("stereo_params.npz")

caps = open_pair()  # autofocus coupé, mêmes réglages que capture.py

while True:
    frame_left, frame_right = read_pair(caps)
    ret1 = ret2 = frame_left is not None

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

for cap in caps:
    cap.release()
cv2.destroyAllWindows()