"""Tests de stereo_simple.py sur le banc virtuel (simulation.py).
    python -m pytest test_stereo_simple.py -v
"""
import numpy as np
import pytest

import poc_tracking_aruco as trk
import simulation as S
import stereo_simple as SP
from stereo_core import StereoRig

TIP = np.array([0.0, 0.0, -100.0])          # pointe dans le repère du dodécaèdre (mm), comme la simulation


class NpzLike(dict):
    files = property(lambda self: list(self.keys()))


@pytest.fixture(scope="module")
def setup():
    trk.OUTPUT_DIR = "/nonexistent"          # modèle théorique du dodécaèdre
    rig = S.Rig()
    table = S.default_table(rig)
    srig = StereoRig(NpzLike(rig.stereo_params()))
    det = __import__("cv2").aruco.ArucoDetector(trk.DICT, __import__("cv2").aruco.DetectorParameters())
    p = det.getDetectorParameters()
    p.cornerRefinementMethod = __import__("cv2").aruco.CORNER_REFINE_SUBPIX
    det.setDetectorParameters(p)
    return rig, table, srig, SP.make_models(), det


@pytest.mark.parametrize("height", [40.0, 70.0])
def test_tip_height_matches_truth(setup, height):
    rig, table, srig, models, det = setup
    quads, needle, truth = S.scene(table, needle_height=height)
    left, right = rig.render_pair(quads + needle)
    m = SP.mesurer(srig, models, det, left, right, TIP)
    assert m["poses"]["plaque"] is not None and m["poses"]["aiguille"] is not None, m["why"]
    tip = truth["aiguille"][:3, :3] @ TIP + truth["aiguille"][:3, 3]
    true_h = float((tip - table.origin) @ table.n)
    assert m["hauteur"] == pytest.approx(true_h, abs=0.3)
    assert m["plate_side"] == pytest.approx(30.0, abs=0.15)
    lines = SP.status_lines(m, TIP, False, 4.0, "")
    assert lines[1][1] == SP.GREEN and lines[2][1] == SP.GREEN and lines[3][1] == SP.GREEN
    img = SP.draw(left, right, m, lines)
    assert img.shape[1] == SP.VIEW_W


def test_swapped_cameras_are_reported(setup):
    rig, table, srig, models, det = setup
    quads, needle, _ = S.scene(table)
    left, right = rig.render_pair(quads + needle)
    m = SP.mesurer(srig, models, det, right, left, TIP)      # images échangées
    assert m["poses"]["plaque"] is None and m["poses"]["aiguille"] is None
    lines = SP.status_lines(m, TIP, False, 4.0, "")
    assert lines[2][1] == SP.RED and "PAS DE STEREO" in lines[2][0] and "ecart vertical" in lines[2][0]
    assert "hauteur" not in m


def test_plate_hidden_keeps_last_pose(setup):
    rig, table, srig, models, det = setup
    quads, needle, truth = S.scene(table, needle_height=50.0)
    left, right = rig.render_pair(quads + needle)
    m0 = SP.mesurer(srig, models, det, left, right, TIP)
    only_needle_l, only_needle_r = rig.render_pair(needle)
    m1 = SP.mesurer(srig, models, det, only_needle_l, only_needle_r, TIP, m0["poses"]["plaque"])
    assert m1["poses"]["plaque"] is None and m1["hauteur"] == pytest.approx(m0["hauteur"], abs=0.3)
