"""
Capture des paires d'images de calibration.

Touches : s = sauvegarder la paire (seulement si le damier est vu dans les DEUX images)
          f / g = diminuer / augmenter la mise au point     q = quitter

Conseils : damier rigide et bien plan, IMMOBILE au moment de 's' (le poser ou
le caler), bon éclairage (moins de flou), varier fortement les inclinaisons
(±30-45° dans les deux sens) et couvrir les bords et les coins des images.
"""

import os

import cv2

from camera_settings import change_focus, open_pair, read_pair

CHECKERBOARD = (7, 6)

os.makedirs("calibration_images/left", exist_ok=True)
os.makedirs("calibration_images/right", exist_ok=True)

caps = open_pair()
index = len(os.listdir("calibration_images/left"))


def board_visible(frame):
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
    ok, _ = cv2.findChessboardCorners(small, CHECKERBOARD, cv2.CALIB_CB_FAST_CHECK)
    return ok


def sharpness(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


while True:
    frame_left, frame_right = read_pair(caps)
    if frame_left is None:
        print("Erreur de lecture camera")
        break

    preview_height = 480
    previews = []
    for frame in (frame_left, frame_right):
        p = cv2.resize(frame, (int(preview_height * frame.shape[1] / frame.shape[0]), preview_height))
        cv2.putText(p, f"nettete {sharpness(frame):.0f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        previews.append(p)
    cv2.putText(previews[0], f"paires : {index}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Stereo capture", cv2.hconcat(previews))

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        if board_visible(frame_left) and board_visible(frame_right):
            cv2.imwrite(f"calibration_images/left/{index:02d}.png", frame_left)
            cv2.imwrite(f"calibration_images/right/{index:02d}.png", frame_right)
            print(f"Paire {index} sauvegardee ({frame_left.shape[1]}x{frame_left.shape[0]})")
            index += 1
        else:
            print("Paire REFUSEE : damier non vu entierement dans les deux images")
    elif key == ord("f"):
        change_focus(caps, -5)
    elif key == ord("g"):
        change_focus(caps, +5)
    elif key == ord("q"):
        break

for cap in caps:
    cap.release()
cv2.destroyAllWindows()
