import sys
import math
from collections import deque
import cv2 as cv
import numpy as np


def nothing(_):
    pass


def main(argv):
    cam_index = int(argv[0]) if len(argv) > 0 else 0
    cap = cv.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Impossible d'ouvrir la caméra", cam_index)
        return -1

    win = "Reglages"
    cv.namedWindow(win)
    cv.createTrackbar("Canny bas", win, 50, 255, nothing)
    cv.createTrackbar("Canny haut", win, 150, 255, nothing)
    cv.createTrackbar("Hough seuil", win, 50, 200, nothing)
    cv.createTrackbar("Longueur min", win, 30, 400, nothing)
    cv.createTrackbar("Ecart max", win, 15, 100, nothing)
    cv.createTrackbar("Tol angle (deg)", win, 5, 30, nothing)
    cv.createTrackbar("Tol distance (px)", win, 10, 50, nothing)
    cv.createTrackbar("Lissage", win, 4, 9, nothing)  # 0 = aucun lissage

    roi = None          # (x, y, w, h) ou None = image entière
    smoothed = None     # (p1, p2) extrémités lissées
    lost = 0            # nombre d'images consécutives sans détection
    lengths = deque(maxlen=30)

    print("Touches : r = choisir une zone (ROI), c = effacer la zone, q = quitter")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lecture de la caméra impossible")
            break

        c_low = cv.getTrackbarPos("Canny bas", win)
        c_high = cv.getTrackbarPos("Canny haut", win)
        h_thr = max(1, cv.getTrackbarPos("Hough seuil", win))
        min_len = cv.getTrackbarPos("Longueur min", win)
        max_gap = cv.getTrackbarPos("Ecart max", win)
        ang_tol = cv.getTrackbarPos("Tol angle (deg)", win)
        dist_tol = max(1, cv.getTrackbarPos("Tol distance (px)", win))
        alpha = 1.0 / (1 + cv.getTrackbarPos("Lissage", win))

        # Zone d'intérêt : ignore les lignes parasites en dehors de la zone
        if roi is not None:
            x, y, w, h = roi
            sub = frame[y:y + h, x:x + w]
            ox, oy = x, y
        else:
            sub, ox, oy = frame, 0, 0

        gray = cv.cvtColor(sub, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, (5, 5), 0)
        edges = cv.Canny(blur, c_low, c_high, None, 3)
        lines = cv.HoughLinesP(edges, 1, np.pi / 180, h_thr, None, min_len, max_gap)

        result = frame.copy()
        if roi is not None:
            cv.rectangle(result, (roi[0], roi[1]),
                         (roi[0] + roi[2], roi[1] + roi[3]), (255, 255, 0), 1)
        found = False

        if lines is not None:
            # Segments en coordonnées de l'image complète
            segs = lines.reshape(-1, 4).astype(float) + np.array([ox, oy, ox, oy])
            sd = segs[:, 2:] - segs[:, :2]
            sl = np.hypot(sd[:, 0], sd[:, 1]) + 1e-9

            # 1. Droite de référence : celle de l'image précédente (suivi),
            #    sinon le segment le plus long
            if smoothed is not None:
                r0 = smoothed[0]
                d = smoothed[1] - smoothed[0]
            else:
                k = int(np.argmax(sl))
                r0 = segs[k, :2]
                d = sd[k]
            d = d / (np.linalg.norm(d) + 1e-9)
            normal = np.array([-d[1], d[0]])

            # 2. Garder tous les segments alignés avec la référence
            #    (même direction, et proches de la droite : les deux bords de
            #    l'aiguille et les fragments dus aux reflets)
            dist1 = np.abs((segs[:, :2] - r0) @ normal)
            dist2 = np.abs((segs[:, 2:] - r0) @ normal)
            cosang = np.clip(np.abs((sd @ d) / sl), 0, 1)
            ang = np.degrees(np.arccos(cosang))
            keep = (dist1 < dist_tol) & (dist2 < dist_tol) & (ang < ang_tol)

            for i, s in enumerate(segs):  # rouge = rejeté, jaune = retenu
                color = (0, 255, 255) if keep[i] else (0, 0, 255)
                cv.line(result, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])),
                        color, 1, cv.LINE_AA)

            if keep.sum() > 0:
                # 3. Une seule droite ajustée sur tous les points retenus,
                #    extrémités par projection (au lieu des bouts d'un segment)
                pts = np.vstack([segs[keep, :2], segs[keep, 2:]]).astype(np.float32)
                vx, vy, x0, y0 = cv.fitLine(pts, cv.DIST_HUBER, 0, 0.01, 0.01).flatten()
                t = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
                p1 = np.array([x0 + vx * t.min(), y0 + vy * t.min()])
                p2 = np.array([x0 + vx * t.max(), y0 + vy * t.max()])

                # 4. Lissage temporel (même ordre p1/p2 d'une image à l'autre)
                if smoothed is None:
                    smoothed = (p1, p2)
                else:
                    s1, s2 = smoothed
                    if np.linalg.norm(p1 - s1) + np.linalg.norm(p2 - s2) > \
                       np.linalg.norm(p1 - s2) + np.linalg.norm(p2 - s1):
                        p1, p2 = p2, p1
                    smoothed = (s1 + alpha * (p1 - s1), s2 + alpha * (p2 - s2))
                found = True
                lost = 0

        if not found:
            lost += 1
            if lost > 10:       # suivi perdu : on repart du segment le plus long
                smoothed = None
                lengths.clear()

        if smoothed is not None:
            a, b = smoothed
            length = float(np.linalg.norm(b - a))
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            if found:
                lengths.append(length)
            cv.line(result, tuple(a.astype(int)), tuple(b.astype(int)),
                    (0, 255, 0), 2, cv.LINE_AA)
            cv.circle(result, tuple(a.astype(int)), 5, (255, 0, 0), -1)
            cv.circle(result, tuple(b.astype(int)), 5, (0, 0, 255), -1)
            txt = f"Longueur : {length:.1f} px   Angle : {angle:.1f} deg"
            cv.putText(result, txt, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7,
                       (0, 255, 0), 2)
            if len(lengths) >= 10:
                cv.putText(result, f"Ecart-type longueur (30 img) : "
                                   f"{np.std(lengths):.2f} px",
                           (10, 58), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv.putText(result, "Aiguille non detectee", (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv.imshow("Camera + aiguille", result)
        cv.imshow("Contours (Canny)", edges)

        key = cv.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            r = cv.selectROI("Selection zone", frame, False)
            cv.destroyWindow("Selection zone")
            roi = tuple(int(v) for v in r) if r[2] > 0 and r[3] > 0 else None
            smoothed = None
            lengths.clear()
        elif key == ord("c"):
            roi = None
            smoothed = None
            lengths.clear()

    cap.release()
    cv.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))