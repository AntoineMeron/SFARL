"""
Banc stéréo VIRTUEL du montage SFALR, pour tester toute la chaîne sans caméras.

Caméra gauche 1456 x 1088 (type IMX296 global shutter), caméra droite 1600 x 1200 (8 MP),
écartées de 150 mm, convergentes vers un point à 25 cm, table vue en plongée à 45°.
Objets : planche ChArUco (calibration), plaque fantôme (ids 20-31), planche peau (11-19),
dodécaèdres sonde (0-10) et aiguille (32-42) au modèle de poc_tracking_aruco.py.
Les images rendues sont BRUTES (avec distorsion), comme celles des caméras.

    python simulation.py        # démo : calibration virtuelle, puis suivi et profondeur
"""

import os

import cv2
import numpy as np

import poc_tracking_aruco as trk
import reglages as R
from stereo_core import distortion_is_invertible

DICT = R.DICT


def rot(axis, deg):
    axis = np.asarray(axis, float)
    return cv2.Rodrigues(axis / np.linalg.norm(axis) * np.deg2rad(deg))[0]


# ---------------------------------------------------------------------------
# Textures et objets ("quads" : coins HG HD BD BG en mm, texture, couche)
# ---------------------------------------------------------------------------

def marker_square(marker_id, marker_mm, quiet=1.0, px=300):
    """Marqueur avec sa marge blanche (quiet cases), comme les autocollants."""
    side = marker_mm * (6 + 2 * quiet) / 6
    tex = np.full((px, px), 255, np.uint8)
    m = int(round(px * marker_mm / side))
    o = (px - m) // 2
    tex[o:o + m, o:o + m] = cv2.aruco.generateImageMarker(DICT, marker_id, m)
    return tex, side


def board_texture(board, w_mm, h_mm, margin_mm, px_per_mm=8):
    img = board.generateImage((int(w_mm * px_per_mm), int(h_mm * px_per_mm)), marginSize=0, borderBits=1)
    m = int(margin_mm * px_per_mm)
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def rect_corners(center, u, v_down, w, h):
    return np.array([center - w / 2 * u - h / 2 * v_down, center + w / 2 * u - h / 2 * v_down,
                     center + w / 2 * u + h / 2 * v_down, center - w / 2 * u + h / 2 * v_down])


def quad(corners, tex, layer):
    c = np.asarray(corners, float)
    n = np.cross(c[1] - c[0], c[0] - c[3])
    return (c, tex, n / np.linalg.norm(n), layer)


class Table:
    """Plan de la table : origine, axes ex, ey dans le plan, n vers les caméras."""

    def __init__(self, origin, view_elevation_deg=45.0):
        a = np.radians(90.0 - view_elevation_deg)
        self.origin = np.asarray(origin, float)
        self.n = np.array([0.0, -np.sin(a), -np.cos(a)])
        self.ex = np.array([1.0, 0.0, 0.0])
        self.ey = np.cross(self.ex, self.n)

    def point(self, x, y, h=0.0):
        return self.origin + x * self.ex + y * self.ey + h * self.n

    def background(self, size=320.0):
        return quad(rect_corners(self.point(0, 0, -0.3), self.ex, self.ey, size, size),
                    np.full((16, 16), 185, np.uint8), 0)

    def grid_board(self, board, cols, rows, marker_mm, sep_mm, x, y):
        """Plaque ou planche ArUco posée à plat. Retourne (quad, pose 4x4 mm du repère de la
        planche dans le monde : origine au coin HG du 1er marqueur, x à droite, y vers le bas)."""
        w = cols * marker_mm + (cols - 1) * sep_mm
        h = rows * marker_mm + (rows - 1) * sep_mm
        c = self.point(x, y)
        q = quad(rect_corners(c, self.ex, self.ey, w + 2 * sep_mm, h + 2 * sep_mm),
                 board_texture(board, w, h, sep_mm), 1)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([self.ex, self.ey, np.cross(self.ex, self.ey)])
        T[:3, 3] = c - w / 2 * self.ex - h / 2 * self.ey
        return q, T


def dodeca_quads(first_id, T_world):
    """Autocollants (marqueur + marge) des faces F0 à F10 d'un dodécaèdre de pose T_world (mm)."""
    out = []
    mlen = trk.DODECA_MARKER_LEN * 1000
    for k, (c, u, v, n) in enumerate(trk.dodeca_faces(trk.DODECA_EDGE)):
        tex, side = marker_square(first_id + k, mlen)
        Rw, tw = T_world[:3, :3], T_world[:3, 3]
        out.append(quad(rect_corners(Rw @ (c * 1000) + tw, Rw @ u, -(Rw @ v), side, side), tex, 3))
    return out


def tool_pose(table, x, y, height, tilt_deg=0.0, tilt_axis=(1, 0, 0), yaw_deg=0.0):
    """Pose (4x4, mm, monde) d'un dodécaèdre dont la face de fixation (-Z) regarde la table,
    incliné de tilt_deg ; son centre est à `height` mm au-dessus du point (x, y) de la table."""
    z = table.n
    x_axis = rot(z, yaw_deg) @ table.ex
    Rb = np.column_stack([x_axis, np.cross(z, x_axis), z])
    Rt = rot(Rb @ np.asarray(tilt_axis, float), tilt_deg)
    T = np.eye(4)
    T[:3, :3] = Rt @ Rb
    T[:3, 3] = table.point(x, y, height)
    return T


# ---------------------------------------------------------------------------
# Banc stéréo
# ---------------------------------------------------------------------------

class Rig:
    def __init__(self, baseline=150.0, converge_mm=250.0,
                 left=dict(size=(1456, 1088), f=1250.0, dist=(-0.06, 0.08, 0, 0, 0)),
                 right=dict(size=(1600, 1200), f=1350.0, dist=(0.032, -0.205, 0, 0, 0.168))):
        theta = np.degrees(np.arctan(baseline / 2 / converge_mm))
        self.cams = []
        for spec, Rc, C in ((left, rot([0, 1, 0], -theta), np.zeros(3)),
                            (right, rot([0, 1, 0], theta), np.array([baseline, 0.0, 0.0]))):
            w, h = spec["size"]
            K = np.array([[spec["f"], 0, w / 2], [0, spec["f"], h / 2], [0, 0, 1.0]])
            self.cams.append(dict(K=K, D=np.array(spec["dist"], float), R=Rc, C=C, size=(w, h)))
        self.target = np.array([baseline / 2, 0.0, converge_mm])
        self._maps = {}

    def stereo_params(self, with_maps=False):
        l, r = self.cams
        Rlr = r["R"] @ l["R"].T
        T = (r["R"] @ (l["C"] - r["C"])).reshape(3, 1)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(l["K"], l["D"], r["K"], r["D"], l["size"], Rlr, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        p = dict(K_left=l["K"], dist_left=l["D"].reshape(1, 5), K_right=r["K"], dist_right=r["D"].reshape(1, 5),
                 R=Rlr, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                 image_size_left=np.array(l["size"]), image_size_right=np.array(r["size"]))
        if with_maps:
            for k, (cam, Rr, Pr) in enumerate(((l, R1, P1), (r, R2, P2))):
                p[f"map{k + 1}x"], p[f"map{k + 1}y"] = cv2.initUndistortRectifyMap(
                    cam["K"], cam["D"], Rr, Pr, l["size"], cv2.CV_32FC1)
        return p

    def world_to_left(self, T_world):
        """Pose 4x4 (mm, monde) -> pose dans le repère de la caméra gauche (mm)."""
        A = np.eye(4)
        A[:3, :3] = self.cams[0]["R"]
        A[:3, 3] = -self.cams[0]["R"] @ self.cams[0]["C"]
        return A @ T_world

    def _map(self, side):
        if side not in self._maps:
            cam = self.cams[side]
            w, h = cam["size"]
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
            pts = np.stack([xs, ys], -1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, cam["K"], cam["D"], P=cam["K"]).reshape(-1, 2)
            und[~distortion_is_invertible(pts, cam["K"], cam["D"])] = -1e5
            und = und.reshape(h, w, 2).astype(np.float32)
            valid = und[und[..., 0] > -1e4]
            self._maps[side] = (und, np.floor(valid.min(0)).astype(int), np.ceil(valid.max(0)).astype(int))
        return self._maps[side]

    def render(self, quads, side, noise=2.0, seed=0):
        cam = self.cams[side]
        und, lo, hi = self._map(side)
        size = (int(hi[0] - lo[0] + 2), int(hi[1] - lo[1] + 2))
        img = np.full((size[1], size[0]), 110, np.float32)
        P = cam["K"] @ np.hstack([cam["R"], (-cam["R"] @ cam["C"]).reshape(3, 1)])
        shift = np.float32([-lo[0], -lo[1]])
        for corners, tex, normal, layer in sorted(
                quads, key=lambda q: (q[3], -np.linalg.norm(q[0].mean(0) - cam["C"]))):
            if np.dot(cam["C"] - corners.mean(0), normal) <= 0:
                continue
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

    def render_pair(self, quads, left_only=(), seed=0):
        """left_only : objets vus seulement par la caméra gauche (main devant la droite)."""
        return self.render(list(quads) + list(left_only), 0, seed=seed), self.render(quads, 1, seed=seed)

    # --- calibration ChArUco virtuelle --------------------------------------------------
    def write_calibration_images(self, folder, n_pairs=25, seed=1):
        from stereo_core import detect_charuco, make_charuco_detector
        board = R.charuco_board()
        det = make_charuco_detector(board)
        cols, rows = R.CHARUCO_SQUARES
        w, h = cols * R.CHARUCO_SQUARE_MM, rows * R.CHARUCO_SQUARE_MM
        tex = board_texture(board, w, h, 10)
        os.makedirs(os.path.join(folder, "left"), exist_ok=True)
        os.makedirs(os.path.join(folder, "right"), exist_ok=True)
        rng = np.random.default_rng(seed)
        k = 0
        while k < n_pairs:
            c = self.target + np.array([rng.uniform(-70, 70), rng.uniform(-50, 50), rng.uniform(-30, 80)])
            Rb = rot([1, 0, 0], rng.uniform(-40, 40)) @ rot([0, 1, 0], rng.uniform(-40, 40)) \
                @ rot([0, 0, 1], rng.uniform(-30, 30))
            ex, ey = Rb[:, 0], Rb[:, 1]
            if np.dot(np.cross(ex, -ey), self.target - c) < 0:
                ex = -ex
            q = quad(rect_corners(c, ex, ey, w + 20, h + 20), tex, 1)
            left, right = self.render_pair([q], seed=k)
            ids = [detect_charuco(det, im)[0] for im in (left, right)]
            if all(i is not None for i in ids) and len(np.intersect1d(*ids)) >= 12:
                cv2.imwrite(os.path.join(folder, "left", f"{k:02d}.png"), left)
                cv2.imwrite(os.path.join(folder, "right", f"{k:02d}.png"), right)
                k += 1


def default_table(rig):
    return Table(rig.target + np.array([0.0, 0.0, 10.0]))


def scene(table, needle_height=40.0, needle_tilt=20.0, probe_xy=(-45.0, 25.0), needle_xy=(25.0, 5.0)):
    """Scène complète. Retourne (quads hors aiguille, quads aiguille, vérités)."""
    plate, T_plate = table.grid_board(trk.phantom_board(), 4, 3, trk.PHANTOM_MARKER_LEN * 1000,
                                      trk.PHANTOM_SEP * 1000, 50, 50)
    skin, T_skin = table.grid_board(R.skin_board(), *R.SKIN_BOARD, R.SKIN_MARKER_MM, R.SKIN_SEP_MM,
                                    -80, 45)
    T_probe = tool_pose(table, *probe_xy, 60.0, tilt_deg=10, tilt_axis=(0, 1, 0), yaw_deg=30)
    T_needle = tool_pose(table, *needle_xy, needle_height, tilt_deg=needle_tilt, yaw_deg=-20)
    quads = [table.background(), plate, skin] + dodeca_quads(trk.PROBE_IDS_START, T_probe)
    return quads, dodeca_quads(trk.NEEDLE_IDS_START, T_needle), dict(
        plaque=T_plate, sonde=T_probe, aiguille=T_needle, peau=T_skin)


if __name__ == "__main__":
    import subprocess
    import sys
    import tempfile

    import suivi_stereo as S
    from stereo_core import StereoRig

    rig = Rig()
    work = tempfile.mkdtemp(prefix="sim_")
    print("1) images de calibration ChArUco virtuelles ->", work)
    rig.write_calibration_images(os.path.join(work, "calibration_images"))
    here = os.path.dirname(os.path.abspath(__file__))
    print("2) calibration_stereo.py")
    out = subprocess.run([sys.executable, os.path.join(here, "calibration_stereo.py")], cwd=work,
                         capture_output=True, text=True)
    print("\n".join("   " + l for l in out.stdout.splitlines() if "RMS stereo" in l or "Baseline" in l
                    or "ATTENTION" in l or "retenu" in l))
    params = np.load(os.path.join(work, "stereo_params.npz"))
    stereo = StereoRig(params)
    tracker = S.StereoTracker(stereo, rig.cams[0]["size"])
    table = default_table(rig)
    print("3) suivi : profondeur de la pointe (vraie valeur) -> mesure")
    trk.p_needle_tip = np.array([0.0, 0.0, -0.100])          # pointe 100 mm sous le centre
    trk.needle_axis = np.array([0.0, 0.0, -1.0])
    for h in (130.0, 90.0, 70.0):
        quads, needle, truth = scene(table, needle_height=h)
        left, right = rig.render_pair(quads + needle)
        for _ in range(5):
            o = tracker.process_pair(left, right, 0.0)
        Tn = truth["aiguille"]
        tip = Tn[:3, :3] @ np.array([0, 0, -100.0]) + Tn[:3, 3]
        true_depth = -float((tip - table.origin) @ table.n)
        m = trk.phantom_metrics(o["rel"]["sonde"], o["rel"]["aiguille"])
        print(f"   profondeur vraie {true_depth:6.2f} mm -> mesuree {m['profondeur_mm']:6.2f} mm | "
              f"sources {o['stereo']['kind']}")
