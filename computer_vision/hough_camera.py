import sys
import math
import cv2 as cv
import numpy as np


def nothing(_):
    pass


def main(argv):
    # Index de la caméra : python hough_camera.py 1  (0 par défaut)
    cam_index = int(argv[0]) if len(argv) > 0 else 0
    cap = cv.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Impossible d'ouvrir la caméra", cam_index)
        return -1

    # Fenêtre de réglages avec curseurs
    win = "Reglages"
    cv.namedWindow(win)
    cv.createTrackbar("Canny bas", win, 50, 255, nothing)
    cv.createTrackbar("Canny haut", win, 150, 255, nothing)
    cv.createTrackbar("Hough seuil", win, 50, 200, nothing)
    cv.createTrackbar("Longueur min", win, 50, 400, nothing)
    cv.createTrackbar("Ecart max", win, 10, 100, nothing)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lecture de la caméra impossible")
            break

        # Lecture des curseurs
        c_low = cv.getTrackbarPos("Canny bas", win)
        c_high = cv.getTrackbarPos("Canny haut", win)
        h_thr = max(1, cv.getTrackbarPos("Hough seuil", win))
        min_len = cv.getTrackbarPos("Longueur min", win)
        max_gap = cv.getTrackbarPos("Ecart max", win)

        # 1. Niveaux de gris + flou gaussien (réduction du bruit)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, (5, 5), 0)

        # 2. Détection de contours (Canny)
        edges = cv.Canny(blur, c_low, c_high, None, 3)

        # 3. Hough probabiliste
        lines = cv.HoughLinesP(edges, 1, np.pi / 180, h_thr, None, min_len, max_gap)

        result = frame.copy()
        longest = None
        longest_len = 0

        if lines is not None:
            # Accepte les formats (N, 1, 4) et (N, 4) selon la version d'OpenCV
            for l in lines.reshape(-1, 4):
                x1, y1, x2, y2 = (int(v) for v in l)
                cv.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2, cv.LINE_AA)
                length = math.hypot(x2 - x1, y2 - y1)
                if length > longest_len:
                    longest_len = length
                    longest = (x1, y1, x2, y2)

        # Segment le plus long en vert (candidat "aiguille") + longueur en pixels
        if longest is not None:
            x1, y1, x2, y2 = longest
            cv.line(result, (x1, y1), (x2, y2), (0, 255, 0), 3, cv.LINE_AA)
            cv.putText(result, f"Plus long : {longest_len:.0f} px", (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv.imshow("Camera + lignes detectees", result)
        cv.imshow("Contours (Canny)", edges)

        key = cv.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

