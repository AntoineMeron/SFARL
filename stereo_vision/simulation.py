"""
Banc stéréo VIRTUEL pour tester toute la chaîne sans caméras.

Deux caméras 1920x1080 (f = 1420 px, distorsion réaliste), écartées de
150 mm et convergentes vers un point à 25 cm ; une table vue en plongée à
50°, le damier de calibration, des cales et le cube ArUco de l'autre groupe
(ids 5-9, arête 30 mm, marqueurs 24 mm). Les images rendues sont des images
BRUTES (avec distorsion), comme celles des webcams.

    python simulation.py      # démo : calibration virtuelle + mesures de hauteur

Utilisé par test_aruco_stereo.py.
"""

import os

import cv2
import numpy as np

from aruco_stereo import cube_model, distortion_is_invertible

W, H = 1920, 1080
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CHESSBOARD = (7, 6)
SQUARE = 20.0


def rot(axis, deg):
    axis = np.asarray(axis, float)
    return cv2.Rodrigues(axis / np.linalg.norm(axis) * np.deg2rad(deg))[0]


# ---------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------

def marker_face(marker_id, face_mm, marker_mm, px=360):
    tex = np.full((px, px), 255, np.uint8)
    m = int(round(px * marker_mm / face_mm))
    o = (px - m) // 2
    if hasattr(cv2.aruco, "generateImageMarker"):
        tex[o:o + m, o:o + m] = cv2.aruco.generateImageMarker(DICT, marker_id, m)
    else:
        tex[o:o + m, o:o + m] = cv2.aruco.drawMarker(DICT, marker_id, m)
    return tex


def chessboard_texture(pattern=CHESSBOARD, square_px=40, margin_px=40):
    nx, ny = pattern[0] + 1, pattern[1] + 1
    tex = np.full((ny * square_px + 2 * margin_px, nx * square_px + 2 * margin_px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                y, x = margin_px + j * square_px, margin_px + i * square_px
                tex[y:y + square_px, x:x + square_px] = 0
    return tex


def flat(value):
    return np.full((16, 16), value, np.uint8)


# ---------------------------------------------------------------------------
# Géométrie des objets : liste de "quads" (coins HG HD BD BG, texture, normale, couche)
# ---------------------------------------------------------------------------

def rect_corners(center, u, v_down, w, h):
    """Coins HG, HD, BD, BG d'un rectangle (u = droite, v_down = bas de la texture)."""
    return np.array([center - w / 2 * u - h / 2 * v_down, center + w / 2 * u - h / 2 * v_down,
                     center + w / 2 * u + h / 2 * v_down, center - w / 2 * u + h / 2 * v_down])


def quad(corners, tex, layer):
    c = np.asarray(corners, float)
    n = np.cross(c[1] - c[0], c[0] - c[3])          # droite x haut = normale sortante
    return (c, tex, n / np.linalg.norm(n), layer)


class Table:
    """Plan de la table : origine, axes ex, ey dans le plan, n vers les caméras."""

    def __init__(self, origin, view_elevation_deg=50.0):
        a = np.radians(90.0 - view_elevation_deg)
        self.origin = np.asarray(origin, float)
        self.n = np.array([0.0, -np.sin(a), -np.cos(a)])
        self.ex = np.array([1.0, 0.0, 0.0])
        self.ey = np.cross(self.ex, self.n)          # ex x ey = -n : texture vue de face depuis les caméras

    def point(self, x, y, h=0.0):
        return self.origin + x * self.ex + y * self.ey + h * self.n

    def background(self, size=600.0):
        return quad(rect_corners(self.point(0, 0, -0.3), self.ex, self.ey, size, size), flat(185), 0)

    def chessboard(self, x=0.0, y=0.0):
        w, h = (CHESSBOARD[0] + 3) * SQUARE, (CHESSBOARD[1] + 3) * SQUARE   # cases + marge
        return quad(rect_corners(self.point(x, y), self.ex, self.ey, w, h), chessboard_texture(), 1)

    def spacer(self, x, y, height, size=45.0):
        """Cale parallélépipédique (dessus + côtés) de hauteur `height`."""
        if height <= 0:
            return []
        top = quad(rect_corners(self.point(x, y, height), self.ex, self.ey, size, size), flat(120), 2)
        out = [top]
        for u, side in ((self.ex, 1), (self.ex, -1), (self.ey, 1), (self.ey, -1)):
            normal_dir = side * (self.ey if u is self.ex else self.ex)
            c = self.point(x, y, height / 2) + normal_dir * size / 2
            out.append(quad(rect_corners(c, np.cross(self.n, normal_dir), -self.n, size, height),
                            flat(90), 2))
        return out

    def cube_pose(self, x, y, height=0.0, face="dessous", yaw_deg=20.0, edge=30.0):
        """
        Pose (R, centre) du cube posé sur le plan (ou sur une cale de `height` mm).
        face : face posée sur le plan ("dessous" = face -Z, ou "cote" = face -X).
        """
        if face == "dessous":
            z = self.n
            x_axis = rot(self.n, yaw_deg) @ self.ex
        else:                                         # posé sur la face -X
            x_axis = self.n
            z = rot(self.n, yaw_deg) @ self.ey
        R = np.column_stack([x_axis, np.cross(z, x_axis), z])
        return R, self.point(x, y, height + edge / 2)


def cube_quads(R, center, edge=30.0, marker=24.0, first_id=5):
    out = []
    for mid, c in cube_model(first_id, edge, marker).items():
        cw = c @ R.T + center
        u = (cw[1] - cw[0]) / np.linalg.norm(cw[1] - cw[0])
        vd = (cw[3] - cw[0]) / np.linalg.norm(cw[3] - cw[0])
        out.append(quad(rect_corners(cw.mean(0), u, vd, edge, edge), marker_face(mid, edge, marker), 3))
    # face du dessous (sans marqueur)
    zc = center - R[:, 2] * edge / 2
    out.append(quad(rect_corners(zc, R[:, 0], R[:, 1], edge, edge), flat(235), 3))
    return out


# ---------------------------------------------------------------------------
# Banc stéréo
# ---------------------------------------------------------------------------

class Rig:
    """
    Deux caméras réelles (repère monde = caméra gauche « avant convergence »).
    Les caméras sont tournées l'une vers l'autre pour converger à converge_mm.
    """

    def __init__(self, baseline=150.0, converge_mm=250.0, f=1420.0,
                 dist_left=(0.10, 0.0, 0.0, 0.0, 0.0),
                 dist_right=(0.032, -0.205, 0.0, 0.0, 0.168)):
        theta = np.degrees(np.arctan(baseline / 2 / converge_mm))
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        self.cams = [
            dict(K=K, D=np.array(dist_left, float), R=rot([0, 1, 0], -theta), C=np.zeros(3)),
            dict(K=K, D=np.array(dist_right, float), R=rot([0, 1, 0], theta),
                 C=np.array([baseline, 0.0, 0.0])),
        ]
        self.target = np.array([baseline / 2, 0.0, converge_mm])
        self._maps = {}

    def stereo_params(self, with_maps=False):
        """Calibration EXACTE au format de stereo_params.npz."""
        (l, r) = self.cams
        R = r["R"] @ l["R"].T
        T = (r["R"] @ (l["C"] - r["C"])).reshape(3, 1)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(l["K"], l["D"], r["K"], r["D"], (W, H), R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        p = dict(K_left=l["K"], dist_left=l["D"].reshape(1, 5), K_right=r["K"],
                 dist_right=r["D"].reshape(1, 5), R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                 image_size=np.array([W, H]))
        if with_maps:
            for k, (cam, Rr, Pr) in enumerate(((l, R1, P1), (r, R2, P2))):
                mx, my = cv2.initUndistortRectifyMap(cam["K"], cam["D"], Rr, Pr, (W, H), cv2.CV_32FC1)
                p[f"map{k + 1}x"], p[f"map{k + 1}y"] = mx, my
        return p

    def world_to_left(self, X):
        """Point monde -> repère de la caméra gauche (celui de la calibration)."""
        return (np.asarray(X) - self.cams[0]["C"]) @ self.cams[0]["R"].T

    def _map(self, side):
        """Pour chaque pixel BRUT : sa position dans l'image sans distorsion."""
        if side not in self._maps:
            cam = self.cams[side]
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
            pts = np.stack([xs, ys], -1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, cam["K"], cam["D"], P=cam["K"]).reshape(-1, 2)
            ok = distortion_is_invertible(pts, cam["K"], cam["D"])
            und[~ok] = -1e5
            und = und.reshape(H, W, 2).astype(np.float32)
            valid = und[und[..., 0] > -1e4]
            lo = np.floor(valid.min(axis=0)).astype(int)
            hi = np.ceil(valid.max(axis=0)).astype(int)
            self._maps[side] = (und, lo, hi)
        return self._maps[side]

    def render(self, quads, side, noise=2.0, seed=0):
        cam = self.cams[side]
        und, lo, hi = self._map(side)
        size = (int(hi[0] - lo[0] + 2), int(hi[1] - lo[1] + 2))
        img = np.full((size[1], size[0]), 110, np.float32)
        P = cam["K"] @ np.hstack([cam["R"], (-cam["R"] @ cam["C"]).reshape(3, 1)])
        shift = np.float32([-lo[0], -lo[1]])

        def depth(q):
            return -np.linalg.norm(q[0].mean(0) - cam["C"])
        for corners, tex, normal, layer in sorted(quads, key=lambda q: (q[3], depth(q))):
            if np.dot(cam["C"] - corners.mean(0), normal) <= 0:
                continue                               # face cachée
            x = (P @ np.c_[corners, np.ones(4)].T).T
            if np.any(x[:, 2] <= 0):
                continue
            x = (x[:, :2] / x[:, 2:]).astype(np.float32) + shift
            th, tw = tex.shape
            Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), x)
            warped = cv2.warpPerspective(tex.astype(np.float32), Hm, size, flags=cv2.INTER_AREA)
            mask = cv2.warpPerspective(np.ones_like(tex, np.float32), Hm, size)
            img = img * (1 - mask) + warped * mask
        raw = cv2.remap(img, und[..., 0] + shift[0], und[..., 1] + shift[1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=110)
        raw = cv2.GaussianBlur(raw, (3, 3), 0.7)
        raw += np.random.default_rng(seed * 2 + side).normal(0, noise, raw.shape)
        return cv2.cvtColor(np.clip(raw, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def render_pair(self, quads, seed=0):
        return self.render(quads, 0, seed=seed), self.render(quads, 1, seed=seed)

    # --- images de calibration -------------------------------------------------
    def calibration_quads(self, rng):
        """Damier tenu à la main : position et inclinaison aléatoires dans la zone commune."""
        c = self.target + np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(-40, 70)])
        R = rot([1, 0, 0], rng.uniform(-35, 35)) @ rot([0, 1, 0], rng.uniform(-35, 35)) \
            @ rot([0, 0, 1], rng.uniform(-25, 25))
        ex, ey = R[:, 0], R[:, 1]
        n = np.cross(ex, -ey)
        if np.dot(n, self.target - c) < 0:           # face imprimée vers les caméras
            ex = -ex
        w, h = (CHESSBOARD[0] + 3) * SQUARE, (CHESSBOARD[1] + 3) * SQUARE
        return [quad(rect_corners(c, ex, ey, w, h), chessboard_texture(), 1)]

    def write_calibration_images(self, folder, n_pairs=25, seed=1):
        os.makedirs(os.path.join(folder, "left"), exist_ok=True)
        os.makedirs(os.path.join(folder, "right"), exist_ok=True)
        rng = np.random.default_rng(seed)
        k = 0
        while k < n_pairs:
            left, right = self.render_pair(self.calibration_quads(rng), seed=k)
            if all(cv2.findChessboardCorners(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), CHESSBOARD)[0]
                   for i in (left, right)):
                cv2.imwrite(os.path.join(folder, "left", f"{k:02d}.png"), left)
                cv2.imwrite(os.path.join(folder, "right", f"{k:02d}.png"), right)
                k += 1


def default_table(rig):
    return Table(rig.target + np.array([0.0, -15.0, 20.0]))


if __name__ == "__main__":
    import subprocess
    import sys
    import tempfile

    import cube_height as ch

    rig = Rig()
    work = tempfile.mkdtemp(prefix="sim_")
    print("1) images de calibration virtuelles ->", work)
    rig.write_calibration_images(os.path.join(work, "calibration_images"))
    here = os.path.dirname(os.path.abspath(__file__))
    print("2) calibrate.py")
    subprocess.run([sys.executable, os.path.join(here, "calibrate.py")], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    params = np.load(os.path.join(work, "stereo_params.npz"))
    print(f"   baseline calibree {np.linalg.norm(params['T']):.2f} mm (vraie 150.00)")

    os.chdir(work)
    table = default_table(rig)
    tr = ch.CubeTracker(params)
    tr.start_plane_capture()
    left, right = rig.render_pair([table.background(), table.chessboard()])
    for _ in range(ch.PLANE_FRAMES):
        tr.process(left, right)
    print("3) hauteur du cube (vraie valeur = epaisseur de la cale)")
    for h, face in ((0, "dessous"), (0, "cote"), (10, "dessous"), (25, "dessous")):
        R, c = table.cube_pose(30, 0, h, face)
        quads = [table.background()] + table.spacer(30, 0, h) + cube_quads(R, c)
        left, right = rig.render_pair(quads)
        out = tr.process(left, right)
        r = out["raw"]
        print(f"   cale {h:4.1f} mm, pose sur {face:7s} -> bas {r['bottom']:6.2f} mm, "
              f"centre {r['center']:6.2f} mm (vrai {h + 15:.1f})")
