"""
Tests du suivi stéréo sur le banc VIRTUEL de simulation.py (deux caméras de résolutions
différentes convergentes à 25 cm, dodécaèdres, plaque, planche peau, ChArUco).

    cd stereo_dodecaedre
    python -m pytest test_suivi_stereo.py -v        # ~5 min (dont calibration complète)
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import poc_tracking_aruco as trk
import reglages as R
import simulation as S
import suivi_stereo as SS
from stereo_core import StereoRig, estimate_object_pose, model_from_board, StereoMarker

HERE = os.path.dirname(os.path.abspath(__file__))
TIP = np.array([0.0, 0.0, -100.0])          # pointe dans le repère du dodécaèdre aiguille (mm)


class NpzLike(dict):
    files = property(lambda self: list(self.keys()))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Calibrations du suivi par défaut, fichiers dans un dossier temporaire."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trk, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(trk, "p_needle_tip", TIP / 1000)
    monkeypatch.setattr(trk, "needle_axis", np.array([0.0, 0.0, -1.0]))
    monkeypatch.setattr(trk, "skin_plane", None)
    monkeypatch.setattr(trk, "calib_state", {k: False for k in trk.CALIB_FILES})


@pytest.fixture(scope="module")
def rig():
    return S.Rig()


@pytest.fixture(scope="module")
def table(rig):
    return S.default_table(rig)


def make_tracker(rig, params=None):
    return SS.StereoTracker(StereoRig(NpzLike(params or rig.stereo_params())), rig.cams[0]["size"])


def pose_error(rig, T_world_mm, T_meas_m):
    Tt = rig.world_to_left(T_world_mm)
    Tm = T_meas_m.copy()
    Tm[:3, 3] *= 1000
    dp = float(np.linalg.norm(Tm[:3, 3] - Tt[:3, 3]))
    dr = float(np.degrees(np.arccos(np.clip((np.trace(Tm[:3, :3].T @ Tt[:3, :3]) - 1) / 2, -1, 1))))
    return dp, dr


def true_depth(table, T_needle):
    tip = T_needle[:3, :3] @ TIP + T_needle[:3, 3]
    return -float((tip - table.origin) @ table.n)


def m_T(T_mm):
    T = T_mm.copy()
    T[:3, 3] /= 1000
    return T


# ---------------------------------------------------------------------------
# Géométrie
# ---------------------------------------------------------------------------

def test_dodecahedron_model_matches_their_board():
    model = model_from_board(trk.tool_board(trk.NEEDLE_IDS_START))
    assert sorted(model) == list(range(32, 43))
    for k, (c, u, v, n) in enumerate(trk.dodeca_faces(trk.DODECA_EDGE)):
        assert np.allclose(model[32 + k].mean(axis=0), c * 1000, atol=1e-4)
    side = np.linalg.norm(model[32][1] - model[32][0])
    assert side == pytest.approx(trk.DODECA_MARKER_LEN * 1000, abs=1e-4)


def test_exact_pose_and_dropped_marker():
    model = model_from_board(trk.tool_board(trk.PROBE_IDS_START))
    Rt, tt = S.rot([1, 2, 3], 40), np.array([20.0, -10.0, 260.0])
    sm = {i: StereoMarker(i, c @ Rt.T + tt, 13.0, 0.0) for i, c in model.items()}
    sm[3] = StereoMarker(3, sm[3].corners_3d + np.array([2.0, 0, 0]), 13.0, 0.0)   # mal collé
    pose = estimate_object_pose(sm, model, [np.zeros(3), np.array([150.0, 0, 0])], 1.0, -1.0)
    assert 3 not in pose.used_ids and 3 in pose.dropped
    assert np.allclose(pose.R, Rt, atol=1e-9) and np.allclose(pose.t, tt, atol=1e-6)


# ---------------------------------------------------------------------------
# Mesure stéréo avec la calibration exacte
# ---------------------------------------------------------------------------

def test_stereo_poses_are_accurate(rig, table):
    quads, needle, truth = S.scene(table)
    tr = make_tracker(rig)
    out = tr.process_pair(*rig.render_pair(quads + needle), 0.0)
    for name, key in (("sonde", "sonde"), ("aiguille", "aiguille"), ("fantome", "plaque")):
        assert out["stereo"]["kind"][name] == "stereo", out["status"]
        dp, dr = pose_error(rig, truth[key], out["T"][name])
        assert dp < 0.3 and dr < 0.5, (name, dp, dr)


def test_depth_and_relative_orientation(rig, table, monkeypatch):
    monkeypatch.setattr(SS, "SKIN_REFERENCE", "planche")
    tr = make_tracker(rig)
    for height in (90.0, 70.0):                        # pointe 4 puis 24 mm sous la peau
        quads, needle, truth = S.scene(table, needle_height=height)
        pair = rig.render_pair(quads + needle)
        for _ in range(5):
            out = tr.process_pair(*pair, 0.0)
        assert trk.calib_state["peau"] and out["stereo"]["skin_markers"] >= 6
        m = trk.phantom_metrics(out["rel"]["sonde"], out["rel"]["aiguille"])
        assert m["profondeur_mm"] == pytest.approx(true_depth(table, truth["aiguille"]), abs=0.3)
        o = trk.relative_orientation(out["T"]["sonde"], out["T"]["aiguille"])
        o_true = trk.relative_orientation(m_T(truth["sonde"]), m_T(truth["aiguille"]))
        for k in ("angle_3d", "hors_plan", "dans_plan"):
            assert o[k] == pytest.approx(o_true[k], abs=0.5), k


def test_mono_fallback_when_right_camera_is_hidden(rig, table):
    quads, needle, truth = S.scene(table)
    tr = make_tracker(rig)
    out = tr.process_pair(*rig.render_pair(quads, left_only=needle), 10.0)
    assert out["stereo"]["kind"]["aiguille"] == ("mono", 0)
    dp, dr = pose_error(rig, truth["aiguille"], out["T"]["aiguille"])
    assert dp < 3.0 and dr < 2.0
    # le filtre fait moins confiance à la mesure mono, surtout en profondeur
    R_ph = np.linalg.inv(out["T"]["fantome"])[:3, :3]
    c_mono = tr.measurement_cov("aiguille", out["T"]["aiguille"], R_ph)
    tr.process_pair(*rig.render_pair(quads + needle), 10.1)
    c_stereo = tr.measurement_cov("aiguille", out["T"]["aiguille"], R_ph)
    assert np.linalg.eigvalsh(c_mono).max() > 2 * np.linalg.eigvalsh(c_stereo).max()


def test_no_stereo_mono_flicker(rig, table):
    """Stéréo perdue un instant : pas de mesure mono (biaisée en profondeur) injectée dans le
    filtre, il prolonge sa prédiction ; le secours mono ne vient qu'après MONO_AFTER_S."""
    quads, needle, _ = S.scene(table)
    both = rig.render_pair(quads + needle)
    left_only = rig.render_pair(quads, left_only=needle)
    tr = make_tracker(rig)
    tr.process_pair(*both, 0.0)
    out = tr.process_pair(*left_only, 0.1)
    assert "aiguille" not in out["T"] and "prediction" in out["status"]["aiguille"]
    assert out["filtered"]["aiguille"]["coast"]                    # pose prolongée par le filtre
    out = tr.process_pair(*left_only, 0.1 + SS.MONO_AFTER_S)
    assert out["stereo"]["kind"]["aiguille"] == ("mono", 0)


def test_filter_trusts_stereo_realistically(rig, table):
    quads, needle, _ = S.scene(table)
    tr = make_tracker(rig)
    out = tr.process_pair(*rig.render_pair(quads + needle), 0.0)
    R_ph = np.linalg.inv(out["T"]["fantome"])[:3, :3]
    sig = np.sqrt(np.linalg.eigvalsh(tr.measurement_cov("aiguille", out["T"]["aiguille"], R_ph)))
    assert sig.min() >= SS.STEREO_MIN_SIGMA_MM


def test_their_mono_tracker_still_works(rig, table):
    quads, needle, _ = S.scene(table)
    left, _ = rig.render_pair(quads + needle)
    import cv2
    tr = trk.Tracker(rig.cams[0]["K"], rig.cams[0]["D"], rig.cams[0]["size"])
    out = tr.process(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), 0.0)
    assert {"sonde", "aiguille", "fantome"} <= set(out["T"])


def test_skin_plane_follows_board_and_thickness(rig, table, monkeypatch):
    monkeypatch.setattr(SS, "SKIN_REFERENCE", "planche")
    monkeypatch.setattr(R, "SKIN_THICKNESS_MM", 2.0)
    quads, needle, truth = S.scene(table, needle_height=70.0)
    tr = make_tracker(rig)
    pair = rig.render_pair(quads + needle)
    for _ in range(3):
        out = tr.process_pair(*pair, 0.0)
    m = trk.phantom_metrics(out["rel"]["sonde"], out["rel"]["aiguille"])
    # peau 2 mm sous la planche -> pointe 2 mm moins profonde
    assert m["profondeur_mm"] == pytest.approx(true_depth(table, truth["aiguille"]) - 2.0, abs=0.3)


@pytest.mark.parametrize("offset", [0.0, 15.0])
def test_height_relative_to_phantom_plate(rig, table, monkeypatch, offset):
    """Mode par défaut : hauteur mesurée par rapport au plan de la plaque (+ décalage)."""
    monkeypatch.setattr(SS, "PLATE_TO_SKIN_MM", offset)
    assert SS.SKIN_REFERENCE == "plaque"
    tr = make_tracker(rig)
    quads, needle, truth = S.scene(table, needle_height=70.0)
    pair = rig.render_pair(quads + needle)
    for _ in range(5):
        out = tr.process_pair(*pair, 0.0)
    m = trk.phantom_metrics(out["rel"]["sonde"], out["rel"]["aiguille"])
    assert m["ref_plan"] == "peau"
    assert m["profondeur_mm"] == pytest.approx(true_depth(table, truth["aiguille"]) + offset, abs=0.3)


# ---------------------------------------------------------------------------
# Chaîne complète : calibration ChArUco virtuelle -> suivi
# ---------------------------------------------------------------------------

def test_full_chain_with_charuco_calibration(rig, table, tmp_path):
    rig.write_calibration_images(str(tmp_path / "calibration_images"), n_pairs=18)
    run = subprocess.run([sys.executable, os.path.join(HERE, "calibration_stereo.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "ATTENTION" not in run.stdout, run.stdout
    params = np.load(tmp_path / "stereo_params.npz")
    assert np.linalg.norm(params["T"]) == pytest.approx(150.0, abs=0.5)
    assert tuple(params["image_size_right"]) == (1600, 1200)

    tr = make_tracker(rig, {k: params[k] for k in params.files})
    quads, needle, truth = S.scene(table, needle_height=70.0)
    pair = rig.render_pair(quads + needle)
    for _ in range(5):
        out = tr.process_pair(*pair, 0.0)
    m = trk.phantom_metrics(out["rel"]["sonde"], out["rel"]["aiguille"])
    assert m["profondeur_mm"] == pytest.approx(true_depth(table, truth["aiguille"]), abs=0.5)


# ---------------------------------------------------------------------------
# Leur boucle d'interface complète (sans écran) + leur lissage hors ligne
# ---------------------------------------------------------------------------

def test_their_interface_loop_and_smoothing_with_stereo(rig, table, tmp_path, monkeypatch):
    import cv2

    frames = []
    for k in range(6):                                   # aiguille qui descend lentement
        quads, needle, _ = S.scene(table, needle_height=95.0 - 2.0 * k)
        frames.append(rig.render_pair(quads + needle, seed=k))

    class FakeSource:
        def __init__(self):
            self.k = 0

        def read(self):
            self.k += 1
            return frames[(self.k // 4) % len(frames)], self.k / 30.0

        def process(self, tracker, frame, t_cap):
            return tracker.process_pair(frame[0], frame[1], t_cap)

        def view(self, frame, out):
            return SS.draw_stereo_view(frame[0], frame[1], out)

        def info(self):
            return ""

        def close(self):
            pass

    keys = {3: "r", 60: "m", 140: "r", 141: "q"}
    count = {"n": 0}

    def fake_wait(_):
        count["n"] += 1
        return ord(keys.get(count["n"], "\xff"))

    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", fake_wait)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    tr = make_tracker(rig)
    trk.run_tracking(tr, FakeSource(), tr.rig.K[0], tr.rig.D[0])

    poses = [f for f in os.listdir(tmp_path) if f.startswith("poses_") and f.endswith(".csv")]
    assert len(poses) == 1
    with open(tmp_path / poses[0], encoding="utf-8") as f:
        assert sum(1 for _ in f) > 100                  # sonde + aiguille sur ~137 images
    run = subprocess.run([sys.executable, os.path.join(HERE, "lissage_trajectoire.py"), poses[0]],
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert any(f.startswith("lisse_") for f in os.listdir(tmp_path))
