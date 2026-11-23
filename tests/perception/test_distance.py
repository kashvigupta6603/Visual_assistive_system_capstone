import math

import numpy as np
import pytest

from src.fusion.distance_estimator import DistanceEstimator
from tools.calibrate_distance import fit_vfov, pick_threshold


def raw_depth(seed=0):
    d = np.random.default_rng(seed).uniform(100, 900, (416, 416)).astype("float32")  # MiDaS scale
    d[100:300, 100:300] = 950
    return d


def test_normalise_maps_midas_scale_to_unit_range_and_handles_flat_maps():
    n = DistanceEstimator.normalize(raw_depth())
    assert 0.0 <= n.min() and n.max() <= 1.0
    assert DistanceEstimator.normalize(np.zeros((10, 10))).max() == 0.0      # flat map: no false alarm
    assert DistanceEstimator.normalize(np.empty((0, 0))).size == 0


def test_depth_band_does_not_call_everything_very_close():
    e = DistanceEstimator()
    d = raw_depth()
    assert e.estimate(d, [150, 150, 250, 250]) == "very close"
    assert e.estimate(np.zeros((416, 416), "float32"), [0, 0, 50, 50]) == "far"
    assert e.estimate(d, [0, 0, 0, 0]) == "unknown"


def test_size_prior_matches_pinhole_formula():
    e = DistanceEstimator(vfov_deg=60.0)
    f = 240 / math.tan(math.radians(30))                       # frame height 480
    h_px = 1.7 * f / 2.0                                       # a person standing at 2.0 m
    assert e.size_prior_m("person", h_px, 480) == pytest.approx(2.0, abs=0.02)
    assert e.size_prior_m("cup", 100, 480) is None             # unknown class
    assert e.size_prior_m("person", 0, 480) is None


def test_fuse_rules():
    e = DistanceEstimator(vfov_deg=60.0)
    # fills the frame -> very close regardless of anything else
    assert e.fuse("person", [0, 0, 100, 450], 640, 480)[0] == "very close"
    # known class far away -> size prior says far
    band, metres, src = e.fuse("person", [300, 200, 330, 280], 640, 480)
    assert band == "far" and src == "size" and metres > 2.5
    # unknown class without depth -> unknown (never invented)
    assert e.fuse("cup", [10, 10, 40, 50], 640, 480) == ("unknown", None, "none")
    # depth only
    dn = DistanceEstimator.normalize(raw_depth())
    assert e.fuse("cup", [150, 150, 250, 250], 416, 416, dn)[2] == "depth"


def test_fuse_reports_the_nearer_band_when_size_and_depth_disagree():
    e = DistanceEstimator(vfov_deg=60.0)
    far_depth = np.zeros((480, 640), "float32")                 # depth says "far"
    near_box = [200, 80, 300, 400]                              # person filling 67% of height -> close by size
    band, _, src = e.fuse("person", near_box, 640, 480, far_depth)
    assert src == "size+depth" and band in ("close", "very close")


def test_calibration_file_overrides_thresholds_and_marks_calibrated(tmp_path):
    f = tmp_path / "c.json"
    f.write_text('{"vfov_deg": 48.5, "near_depth": 0.8, "mid_depth": 0.5}')
    e = DistanceEstimator(calibration_file=str(f))
    assert e.calibrated and e.vfov_deg == 48.5 and e.near_depth == 0.8
    assert not DistanceEstimator(calibration_file=str(tmp_path / "missing.json")).calibrated


def test_vfov_fit_recovers_the_true_field_of_view():
    true = 52.0
    f = 480 / 2 / math.tan(math.radians(true) / 2)
    samples = [(d, 1.7 * f / d, 480) for d in (1.0, 2.0, 3.0, 4.0)]
    assert fit_vfov(samples, 1.7) == pytest.approx(true, abs=0.2)
    with pytest.raises(ValueError):
        fit_vfov([], 1.7)


def test_pick_threshold():
    assert pick_threshold([0.9, 0.95], [0.5, 0.55]) == pytest.approx(0.725, abs=0.01)
    assert pick_threshold([], [0.5]) is None
