"""
Tests de la chaîne stéréo sur le banc VIRTUEL de simulation.py
(caméras 1920x1080 convergentes à 25 cm, distorsion réaliste, images brutes).

    cd stereo_vision
    python -m pytest test_aruco_stereo.py -v          # ~3 min (dont calibration complète)

Les tests n'utilisent PAS votre stereo_params.npz : ils sont reproductibles.
"""

import csv
import os
import subprocess
import sys

import numpy as np
import pytest

import cube_height as ch
import simulation as S
from aruco_stereo import (
    CubePose,
    cube_heights,
    cube_model,
    detect_chessboard,
    fit_plane,
    needle_depth,
    needle_state,
    rigid_fit,
)

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = 30.0


class NpzLike(dict):
    """Dictionnaire qui se comporte comme np.load(...) pour CubeTracker."""
    files = property(lambda self: list(self.keys()))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    """Les fichiers créés par le suivi (plan, mesures...) vont dans un dossier temporaire."""
    monkeypatch.chdir(tmp_path)
    for name, value in (("PLANE_FRAMES", 5), ("MEASURE_FRAMES", 5), ("TIMEOUT_FRAMES", 20)):
        monkeypatch.setattr(ch, name, value)


@pytest.fixture(scope="module")
def rig():
    return S.Rig()


@pytest.fixture(scope="module")
def table(rig):
    return S.default_table(rig)


@pytest.fixture(scope="module")
def board_pair(rig, table):
    return rig.render_pair([table.background(), table.chessboard()])


def cube_scene(rig, table, height, face="dessous", x=30.0, y=0.0, yaw=20.0):
    R, c = table.cube_pose(x, y, height, face, yaw)
    quads = [table.background(), table.chessboard()] + table.spacer(x, y, height) + S.cube_quads(R, c)
    return rig.render_pair(quads)


def tracker_with_plane(params, board_pair):
    tr = ch.CubeTracker(NpzLike(params))
    tr.start_plane_capture()
    for _ in range(ch.PLANE_FRAMES):
        tr.process(*board_pair)
    assert tr.plane is not None and tr.plane_capture is None, tr.plane_info
    return tr


def rect_from_world(rig, params, X):
    """Point monde -> repère caméra gauche RECTIFIÉE (celui des mesures)."""
    return rig.world_to_left(X) @ params["R1"].T


# ---------------------------------------------------------------------------
# Géométrie pure
# ---------------------------------------------------------------------------

def test_fit_plane_orientation():
    pts = np.array([[0, 0, 500], [100, 0, 500], [0, 100, 500], [50, 50, 500]], float)
    plane = fit_plane(pts)
    assert np.allclose(plane.normal, [0, 0, -1])
    assert plane.signed_distance([0, 0, 480]) == pytest.approx(20)


def test_cube_model_normals_point_outward():
    for c in cube_model(5, EDGE, 24.0).values():
        n = np.cross(c[1] - c[0], c[0] - c[3])           # droite x haut = sortante
        assert np.dot(n, c.mean(0)) > 0


def test_rigid_fit_single_face_no_ambiguity():
    model = cube_model(5, EDGE, 24.0)
    R_true, t_true = S.rot([1, 2, 3], 50), np.array([10.0, -5, 400])
    R, t, rms = rigid_fit(model[5], model[5] @ R_true.T + t_true)
    assert rms < 1e-9 and np.allclose(R, R_true) and np.allclose(t, t_true)


@pytest.mark.parametrize("face", ["dessous", "cote"])
def test_cube_heights_resting_on_any_face(face):
    table = S.Table(np.array([0.0, 0.0, 300.0]))
    plane = fit_plane(np.array([table.point(0, 0), table.point(50, 0), table.point(0, 50)]))
    R, c = table.cube_pose(10, 5, 12.0, face, yaw_deg=33)
    h = cube_heights(plane, CubePose(R, c, 0.0, []), EDGE)
    assert h["bottom"] == pytest.approx(12.0) and h["center"] == pytest.approx(27.0)
    assert h["top"] == pytest.approx(42.0)


def test_needle_geometry_exact():
    plane = fit_plane(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([0, 0, 100.0]))
    d = S.rot([0, 1, 0], 30) @ np.array([0, 0, -1.0])
    tip = 20 * d                                         # entrée en (0, 0, 0)
    center = tip - 95.0 * d
    z, y = -d, np.array([0, 1.0, 0])
    R = np.column_stack([np.cross(y, z), y, z])
    st = needle_state(plane, CubePose(R, center, 0.0, []))
    assert st.tilt_deg == pytest.approx(30)
    assert np.allclose(st.entry_point, 0, atol=1e-9)
    ins, vert = needle_depth(st, 95.0)
    assert ins == pytest.approx(20) and vert == pytest.approx(20 * np.cos(np.radians(30)))


def test_fast_chessboard_detection_is_as_precise(board_pair):
    fast = detect_chessboard(board_pair[0], S.CHESSBOARD, fast=True)
    full = detect_chessboard(board_pair[0], S.CHESSBOARD, fast=False)
    assert fast is not None and full is not None
    assert np.abs(fast - full).max() < 0.05


# ---------------------------------------------------------------------------
# Chaîne complète avec la calibration exacte
# ---------------------------------------------------------------------------

def test_reference_plane(rig, table, board_pair):
    params = rig.stereo_params()
    tr = tracker_with_plane(params, board_pair)
    n_true = params["R1"] @ (rig.cams[0]["R"] @ table.n)
    assert np.degrees(np.arccos(np.clip(tr.plane.normal @ n_true, -1, 1))) < 0.2
    assert tr.plane.signed_distance(rect_from_world(rig, params, table.origin)) == pytest.approx(0, abs=0.2)
    assert os.path.exists(ch.PLANE_FILE)


@pytest.mark.parametrize("height,face", [(0, "dessous"), (0, "cote"), (10, "dessous"),
                                         (25, "dessous"), (40, "cote")])
def test_cube_height(rig, table, board_pair, height, face):
    tr = tracker_with_plane(rig.stereo_params(), board_pair)
    out = tr.process(*cube_scene(rig, table, height, face))
    assert out["pose"] is not None, out["rejected"]
    assert out["raw"]["bottom"] == pytest.approx(height, abs=0.3)
    assert out["raw"]["center"] == pytest.approx(height + EDGE / 2, abs=0.3)


def test_measure_key_writes_csv(rig, table, board_pair):
    tr = tracker_with_plane(rig.stereo_params(), board_pair)
    pair = cube_scene(rig, table, 10)
    tr.start_measure()
    for _ in range(ch.MEASURE_FRAMES):
        tr.process(*pair)
    assert tr.measure_capture is None
    with open(ch.MEASURE_FILE, newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert rows[0][2] == "bas_mm" and len(rows) == 2
    assert float(rows[1][2].replace(",", ".")) == pytest.approx(10, abs=0.3)


def test_plane_capture_without_board_keeps_old_plane(rig, table, board_pair):
    tr = tracker_with_plane(rig.stereo_params(), board_pair)
    old = tr.plane
    no_board = rig.render_pair([table.background()])
    tr.start_plane_capture()
    for _ in range(ch.TIMEOUT_FRAMES + 1):
        tr.process(*no_board)
    assert tr.plane_capture is None and tr.plane is old


def test_files_bound_to_calibration(rig, board_pair):
    params = rig.stereo_params()
    tracker_with_plane(params, board_pair)
    other = dict(params)
    other["P2"] = params["P2"] * 1.01                  # « autre calibration »
    assert ch.CubeTracker(NpzLike(other)).plane is None
    assert ch.CubeTracker(NpzLike(params)).plane is not None


def test_needle_tare_and_depth(rig, table, board_pair):
    """Aiguille inclinée de 25° fixée sous le cube (axe -Z), 80 mm sous le cube."""
    tr = tracker_with_plane(rig.stereo_params(), board_pair)
    center_to_tip = EDGE / 2 + 80.0
    d = S.rot(table.ex + 0.5 * table.ey, 25) @ (-table.n)           # direction de l'aiguille
    entry = table.point(20, 0)

    def needle_pair(inserted):
        z = -d
        x = np.cross(table.ey, z)
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z])
        center = entry + inserted * d - center_to_tip * d
        return rig.render_pair([table.background()] + S.cube_quads(R, center))

    pair = needle_pair(0.0)
    tr.start_tare()
    for _ in range(ch.PLANE_FRAMES):
        tr.process(*pair)
    assert tr.center_to_tip == pytest.approx(center_to_tip, abs=0.5)
    for inserted in (10.0, 30.0):
        for f in tr.filters.values():
            f.reset()
        out = tr.process(*needle_pair(inserted))
        assert out["inserted"] == pytest.approx(inserted, abs=0.5)
        assert out["state"].tilt_deg == pytest.approx(25, abs=0.5)


# ---------------------------------------------------------------------------
# Chaîne complète AVEC calibration (capture virtuelle -> calibrate.py -> mesures)
# ---------------------------------------------------------------------------

def test_full_chain_with_calibration(rig, table, board_pair, tmp_path):
    rig.write_calibration_images(str(tmp_path / "calibration_images"), n_pairs=20)
    run = subprocess.run([sys.executable, os.path.join(HERE, "calibrate.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "ATTENTION" not in run.stdout
    params = np.load(tmp_path / "stereo_params.npz")
    assert np.linalg.norm(params["T"]) == pytest.approx(150.0, abs=0.5)

    tr = tracker_with_plane(params, board_pair)
    for height, face in ((0, "dessous"), (25, "cote")):
        out = tr.process(*cube_scene(rig, table, height, face))
        assert out["raw"]["bottom"] == pytest.approx(height, abs=0.3)
