import cv2
import os

os.makedirs("calibration_images/left", exist_ok=True)
os.makedirs("calibration_images/right", exist_ok=True)

# 1. Utiliser les bons index détectés (changer en 1 et 2)
INDEX_LEFT = 1
INDEX_RIGHT = 2

cap_left = cv2.VideoCapture(INDEX_LEFT, cv2.CAP_DSHOW)
cap_right = cv2.VideoCapture(INDEX_RIGHT, cv2.CAP_DSHOW)

# 2. Forcer le codec MJPG pour autoriser 2 flux simultanés
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
cap_left.set(cv2.CAP_PROP_FOURCC, fourcc)
cap_right.set(cv2.CAP_PROP_FOURCC, fourcc)

# Résolution de capture
WIDTH = 1920  # Essayez d'abord en 1080p pour valider le flux stéréo
HEIGHT = 1080

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

index = 0

while True:
    ret1, frame_left = cap_left.read()
    ret2, frame_right = cap_right.read()

    if not ret1 or not ret2:
        print(f"Erreur de lecture : Caméra Gauche({INDEX_LEFT})={ret1}, Caméra Droite({INDEX_RIGHT})={ret2}")
        break

    # Redimensionnement uniquement pour la fenêtre de prévisualisation
    preview_height = 480
    aspect_left = frame_left.shape[1] / frame_left.shape[0]
    aspect_right = frame_right.shape[1] / frame_right.shape[0]

    preview_left = cv2.resize(frame_left, (int(preview_height * aspect_left), preview_height))
    preview_right = cv2.resize(frame_right, (int(preview_height * aspect_right), preview_height))

    combined = cv2.hconcat([preview_left, preview_right])
    cv2.imshow("Stereo capture", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        cv2.imwrite(f"calibration_images/left/{index:02d}.png", frame_left)
        cv2.imwrite(f"calibration_images/right/{index:02d}.png", frame_right)
        print(f"Paire {index} sauvegardee ({frame_left.shape[1]}x{frame_left.shape[0]})")
        index += 1

    elif key == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()