"""
Tests de bout en bout sur des scènes stéréo SYNTHÉTIQUES.

On rend la scène en coordonnées rectifiées (P1, P2), puis on fabrique les
images BRUTES en appliquant la distorsion inverse de la VRAIE calibration
(stereo_params.npz s'il est présent, sinon une stéréo idéale). On teste donc
exactement ce que verront les caméras.

Scène : damier 7x6 (cases 20 mm) posé sur le fantôme, puis cube de l'autre
groupe (ids 5-9, arête 30 mm, marqueurs 24 mm) monté sur une aiguille
inclinée, enfoncée d'une longueur connue.

    cd stereo_vision
    python -m pytest test_aruco_stereo.py -v
    python test_aruco_stereo.py        # écrit synthetic_*.png pour inspection
"""

import os

import cv2
import numpy as np
import pytest

import cube_height as ch
from aruco_stereo import (
    CubePose,
    cube_model,
    distortion_is_invertible,
    fit_plane,
    needle_depth,
    needle_state,
    rigid_fit,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_FILE = os.path.join(HERE, "stereo_params.npz")
W, H = 1920, 1080

EDGE, MARKER = 30.0, 24.0
NEEDLE_OUT = 80.0                       # aiguille qui dépasse sous le cube
CENTER_TO_TIP = EDGE / 2 + NEEDLE_OUT   # 95 mm
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


# ---------------------------------------------------------------------------
# Caméras : vraie calibration si disponible, sinon stéréo idéale
# ---------------------------------------------------------------------------

def load_params():
    if os.path.exists(PARAMS_FILE):
        d = np.load(PARAMS_FILE)
        return {k: d[k] for k in d.files}, True
    f, B = 2240.0, 150.0
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    P1 = np.array([[f, 0, 960, 0], [0, f, 540, 0], [0, 0, 1, 0]])
    P2 = P1.copy()
    P2[0, 3] = -f * B
    K = P1[:, :3].copy()
    return dict(K_left=K, K_right=K, dist_left=np.zeros(5), dist_right=np.zeros(5),
                R1=np.eye(3), R2=np.eye(3), P1=P1, P2=P2,
                map1x=xs, map1y=ys, map2x=xs, map2y=ys), False


PARAMS, REAL_CALIB = load_params()


class _NpzLike(dict):
    files = property(lambda self: list(self.keys()))


_MAPS = {}


def maps(side):
    """Pour chaque pixel BRUT : sa position rectifiée (hors modèle -> loin)."""
    if side not in _MAPS:
        K, D, R, P = ((PARAMS["K_left"], PARAMS["dist_left"], PARAMS["R1"], PARAMS["P1"]) if side == 0
                      else (PARAMS["K_right"], PARAMS["dist_right"], PARAMS["R2"], PARAMS["P2"]))
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
        pts = np.stack([xs, ys], -1).reshape(-1, 1, 2)
        r = cv2.undistortPoints(pts, K, D, R=R, P=P).reshape(H, W, 2).astype(np.float32)
        ok = distortion_is_invertible(pts, K, D).reshape(H, W)
        r[~ok] = -1e5
        _MAPS[side] = r
    return _MAPS[side]


# ---------------------------------------------------------------------------
# Rendu
# ---------------------------------------------------------------------------

def rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) * np.deg2rad(deg))[0]


def marker_face(marker_id, face_mm, marker_mm, px=360):
    tex = np.full((px, px), 255, np.uint8)
    m = int(round(px * marker_mm / face_mm))
    o = (px - m) // 2
    tex[o:o + m, o:o + m] = cv2.aruco.generateImageMarker(DICT, marker_id, m)
    return tex


def chessboard_texture(pattern=(7, 6), square_px=40, margin_px=40):
    nx, ny = pattern[0] + 1, pattern[1] + 1
    tex = np.full((ny * square_px + 2 * margin_px, nx * square_px + 2 * margin_px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                y, x = margin_px + j * square_px, margin_px + i * square_px
                tex[y:y + square_px, x:x + square_px] = 0
    return tex


def rect_corners(center, u, v_down, w, h):
    """Coins 3D HG, HD, BD, BG d'un rectangle (u = droite, v_down = bas)."""
    return np.array([center - w / 2 * u - h / 2 * v_down, center + w / 2 * u - h / 2 * v_down,
                     center + w / 2 * u + h / 2 * v_down, center - w / 2 * u + h / 2 * v_down])


def render_rect(quads, side, oversize=1600):
    """Image dans l'espace rectifié, élargie de `oversize` px de chaque côté."""
    P = PARAMS["P1"] if side == 0 else PARAMS["P2"]
    cam = np.zeros(3) if side == 0 else np.array([-P[0, 3] / P[0, 0], 0, 0])
    Wc, Hc = W + 2 * oversize, H + 2 * oversize
    img = np.full((Hc, Wc), 110, np.float32)
    order = [quads[0]] + sorted(quads[1:], key=lambda q: -np.linalg.norm(q[0].mean(0) - cam))
    for corners3d, tex, outward in order:
        if np.dot(cam - corners3d.mean(0), outward) <= 0:
            continue                                   # face cachée
        x = (P @ np.c_[corners3d, np.ones(4)].T).T
        x = (x[:, :2] / x[:, 2:] + oversize).astype(np.float32)
        th, tw = tex.shape
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), x)
        warped = cv2.warpPerspective(tex.astype(np.float32), Hm, (Wc, Hc), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.ones_like(tex, np.float32), Hm, (Wc, Hc))
        img = img * (1 - mask) + warped * mask
    return img, oversize


def render_raw(quads, side, noise=2.0):
    """Image BRUTE (avec la distorsion de la caméra)."""
    img, o = render_rect(quads, side)
    m = maps(side)
    raw = cv2.remap(img, m[..., 0] + o, m[..., 1] + o, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=110)
    raw = cv2.GaussianBlur(raw, (3, 3), 0.7)
    raw += np.random.default_rng(side).normal(0, noise, raw.shape)
    return cv2.cvtColor(np.clip(raw, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Scène
# ---------------------------------------------------------------------------

PH_ORIGIN = np.array([70.0, -10.0, 470.0])     # repère caméra gauche rectifiée
PH_R = rot([1, 0, 0], -30)                      # fantôme vu de biais
EX, EY, N_UP = PH_R[:, 0], PH_R[:, 1], -PH_R[:, 2]


def background():
    return (rect_corners(PH_ORIGIN - 0.2 * N_UP, EX, EY, 600, 600),
            np.full((32, 32), 190, np.uint8), N_UP)


def scene_chessboard():
    w, h = 10 * 20.0, 9 * 20.0                  # 8x7 cases + marge d'une case
    return [background(), (rect_corners(PH_ORIGIN, EX, EY, w, h), chessboard_texture(), N_UP)]


def scene_needle(inserted, tilt_deg=25.0, azimuth_deg=40.0, roll_deg=15.0):
    """Aiguille enfoncée de `inserted` mm, axe incliné de tilt_deg."""
    entry = PH_ORIGIN + 20 * EX - 10 * EY
    tilt_axis = np.cos(np.radians(azimuth_deg)) * EX + np.sin(np.radians(azimuth_deg)) * EY
    d = rot(tilt_axis, tilt_deg) @ (-N_UP)       # direction de l'aiguille (vers la pointe)
    tip = entry + inserted * d
    center = tip - CENTER_TO_TIP * d
    z = -d                                       # axe +Z du cube
    x0 = np.cross(EY, z)
    x0 /= np.linalg.norm(x0)
    x = rot(z, roll_deg) @ x0
    R = np.column_stack([x, np.cross(z, x), z])  # repère cube -> caméra

    quads = [background()]
    for mid, c in cube_model(5, EDGE, MARKER).items():
        cw = c @ R.T + center
        u = (cw[1] - cw[0]) / np.linalg.norm(cw[1] - cw[0])
        vd = (cw[3] - cw[0]) / np.linalg.norm(cw[3] - cw[0])
        quads.append((rect_corners(cw.mean(0), u, vd, EDGE, EDGE),
                      marker_face(mid, EDGE, MARKER), np.cross(u, -vd)))
    return quads, dict(center=center, d=d, entry=entry, tilt=tilt_deg, tip=tip, R=R)


def make_tracker(mode):
    ch.RECTIFY_MODE = mode
    ch.PLANE_FILE = os.path.join(HERE, "_test_plane.npz")
    ch.TIP_FILE = os.path.join(HERE, "_test_tip.npz")
    ch.CUBE_EDGE, ch.CUBE_MARKER, ch.CENTER_TO_TIP_MM = EDGE, MARKER, None
    for f in (ch.PLANE_FILE, ch.TIP_FILE):
        if os.path.exists(f):
            os.remove(f)
    return ch.NeedleTracker(_NpzLike(PARAMS))


def run(tr, quads, n=1):
    left, right = render_raw(quads, 0), render_raw(quads, 1)
    for _ in range(n):
        out = tr.process(left, right)
    return out


# ---------------------------------------------------------------------------
# Tests unitaires
# ---------------------------------------------------------------------------

def test_fit_plane_orientation():
    pts = np.array([[0, 0, 500], [100, 0, 500], [0, 100, 500], [50, 50, 500]], float)
    plane = fit_plane(pts)
    assert np.allclose(plane.normal, [0, 0, -1])
    assert plane.signed_distance([0, 0, 480]) == pytest.approx(20)


def test_cube_model_normals_point_outward():
    for c in cube_model(5, EDGE, MARKER).values():
        n = np.cross(c[1] - c[0], c[0] - c[3])           # droite x haut = sortante
        assert np.dot(n, c.mean(0)) > 0


def test_rigid_fit_single_face_no_ambiguity():
    model = cube_model(5, EDGE, MARKER)
    R_true, t_true = rot([1, 2, 3], 50), np.array([10.0, -5, 400])
    R, t, rms = rigid_fit(model[5], model[5] @ R_true.T + t_true)
    assert rms < 1e-9 and np.allclose(R, R_true) and np.allclose(t, t_true)


def test_needle_geometry_exact():
    plane = fit_plane(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([0, 0, 100.0]))
    d = rot([0, 1, 0], 30) @ np.array([0, 0, -1.0])
    tip = 20 * d                                         # entrée en (0, 0, 0)
    center = tip - CENTER_TO_TIP * d
    z = -d
    y = np.array([0, 1.0, 0])
    R = np.column_stack([np.cross(y, z), y, z])
    st = needle_state(plane, CubePose(R, center, 0.0, []))
    assert st.tilt_deg == pytest.approx(30)
    assert np.allclose(st.entry_point, 0, atol=1e-9)
    ins, vert = needle_depth(st, CENTER_TO_TIP)
    assert ins == pytest.approx(20) and vert == pytest.approx(20 * np.cos(np.radians(30)))


# ---------------------------------------------------------------------------
# Tests de bout en bout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["points", "remap"])
def test_plane_from_chessboard(mode):
    tr = make_tracker(mode)
    out = run(tr, scene_chessboard())
    assert out["board_plane"] is not None, "damier non triangulé"
    assert out["square_mm"] == pytest.approx(20.0, abs=0.1)
    plane = out["board_plane"]
    assert np.degrees(np.arccos(np.clip(plane.normal @ N_UP, -1, 1))) < 0.5
    assert plane.signed_distance(PH_ORIGIN) == pytest.approx(0, abs=0.3)


@pytest.mark.parametrize("mode", ["points", "remap"])
def test_needle_depth_end_to_end(mode):
    tr = make_tracker(mode)
    out = run(tr, scene_chessboard())
    tr.toggle_plane(out)                          # 'p' : plan enregistré, damier retiré

    quads, truth = scene_needle(inserted=0.0)     # pointe sur la peau
    out = run(tr, quads, n=ch.MEDIAN_WINDOW)
    assert out["pose"] is not None
    assert np.linalg.norm(out["pose"].t - truth["center"]) < 1.0
    assert out["state"].tilt_deg == pytest.approx(truth["tilt"], abs=1.0)
    tr.tare(out)                                  # 'z'
    assert tr.center_to_tip == pytest.approx(CENTER_TO_TIP, abs=1.0)

    for inserted, tilt in [(15.0, 25.0), (30.0, 25.0), (45.0, 35.0)]:
        tr.f_skin.reset()
        tr.f_height.reset()
        quads, truth = scene_needle(inserted, tilt_deg=tilt)
        out = run(tr, quads, n=ch.MEDIAN_WINDOW)
        assert out["inserted"] == pytest.approx(inserted, abs=1.0), (mode, inserted)
        assert out["vertical"] == pytest.approx(inserted * np.cos(np.radians(tilt)), abs=1.0)
        assert np.linalg.norm(out["state"].entry_point - truth["entry"]) < 1.5


def test_plane_forget_and_calibration_binding():
    tr = make_tracker("points")
    out = run(tr, scene_chessboard())
    tr.toggle_plane(out)                          # enregistré
    assert tr.plane_locked and os.path.exists(ch.PLANE_FILE)
    tr.toggle_plane(out)                          # oublié
    assert tr.plane is None and not os.path.exists(ch.PLANE_FILE)
    quads, _ = scene_needle(10.0)                 # damier retiré
    out = run(tr, quads)
    tr.toggle_plane(out)                          # 'p' sans damier : rien d'enregistré
    assert not tr.plane_locked and not os.path.exists(ch.PLANE_FILE)

    out = run(tr, scene_chessboard())
    tr.toggle_plane(out)
    other = dict(PARAMS)
    other["P2"] = PARAMS["P2"] * 1.01             # « autre calibration »
    tr2 = ch.NeedleTracker(_NpzLike(other))
    assert tr2.plane is None                      # plan d'une autre calibration ignoré


def teardown_module(module):
    for f in ("_test_plane.npz", "_test_tip.npz"):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    print("calibration reelle :", REAL_CALIB)
    for mode in ("points", "remap"):
        tr = make_tracker(mode)
        out = run(tr, scene_chessboard())
        print(f"[{mode}] case damier {out['square_mm']:.3f} mm, planeite {out['plane_rms']:.3f} mm")
        cv2.imwrite(f"synthetic_{mode}_board.png", ch.draw(out, tr))
        tr.toggle_plane(out)
        quads, truth = scene_needle(0.0)
        out = run(tr, quads, n=5)
        tr.tare(out)
        for ins, tilt in [(10, 25), (20, 25), (30, 25), (40, 35)]:
            tr.f_skin.reset()
            tr.f_height.reset()
            quads, truth = scene_needle(ins, tilt_deg=tilt)
            out = run(tr, quads, n=5)
            print(f"[{mode}] vrai {ins:4.1f} mm (incl. {tilt} deg) -> mesure {out['inserted']:6.2f} mm, "
                  f"inclinaison {out['state'].tilt_deg:5.2f} deg, faces {out['pose'].used_ids}, "
                  f"ecart modele {out['pose'].rms_mm:.2f} mm")
        cv2.imwrite(f"synthetic_{mode}_needle.png", ch.draw(out, tr))
    teardown_module(None)
