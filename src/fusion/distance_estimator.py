"""
Turns depth and object size into a coarse distance.

What these numbers are
----------------------
* MiDaS gives RELATIVE inverse depth with an arbitrary scale per frame (values in the
  hundreds, not 0..1).  ``normalize`` maps one frame to 0..1 (2nd-98th percentile), so a
  value of 0.8 only means "near compared with the rest of THIS frame".
* ``size_prior_m`` uses the real height of known classes (a person is ~1.7 m) and the
  camera's vertical field of view: d = H * f / h_pixels.  It is the more trustworthy of the
  two for people and furniture, but only as good as the assumed height and field of view.
  Run ``tools/calibrate_distance.py`` to fit the field of view of YOUR camera.
Neither is a measured distance until calibrated.
"""
import json
import math
from pathlib import Path

import numpy as np

from src.perception.config import KNOWN_HEIGHT_M


class DistanceEstimator:

    def __init__(self, near_depth=0.75, mid_depth=0.45, very_close_m=1.0, close_m=2.5,
                 vfov_deg=60.0, calibration_file=None):
        self.near_depth = near_depth
        self.mid_depth = mid_depth
        self.very_close_m = very_close_m
        self.close_m = close_m
        self.vfov_deg = vfov_deg
        self.calibrated = False
        if calibration_file:
            self.load_calibration(calibration_file)

    # ------------------------------------------------------------------ calibration
    def load_calibration(self, path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text())
        self.near_depth = float(data.get("near_depth", self.near_depth))
        self.mid_depth = float(data.get("mid_depth", self.mid_depth))
        self.vfov_deg = float(data.get("vfov_deg", self.vfov_deg))
        self.calibrated = True
        return True

    # ------------------------------------------------------------------ depth based
    @staticmethod
    def normalize(depth_map):
        """Map a raw MiDaS frame to 0..1 (larger = nearer) using the 2nd-98th percentile."""
        depth = np.asarray(depth_map, dtype=np.float32)
        if depth.size == 0:
            return depth
        lo, hi = np.percentile(depth, [2, 98])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
            return np.zeros_like(depth)
        return np.clip((depth - lo) / (hi - lo), 0.0, 1.0)

    def depth_value(self, depth_map, bbox, normalized=False):
        """Median nearness inside ``bbox`` or None if the box is empty."""
        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape[:2]
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return None
        dm = depth_map if normalized else self.normalize(depth_map)
        return float(np.median(dm[y1:y2, x1:x2]))

    def band_from_depth(self, value):
        if value is None:
            return "unknown"
        if value > self.near_depth:
            return "very close"
        if value > self.mid_depth:
            return "close"
        return "far"

    # backwards compatible entry point used by src/main.py
    def get_distance_category(self, depth_value):
        return self.band_from_depth(depth_value)

    def estimate(self, depth_map, bbox, normalized=False):
        return self.band_from_depth(self.depth_value(depth_map, bbox, normalized))

    # ------------------------------------------------------------------ size based
    def size_prior_m(self, label, box_h_px, frame_h_px):
        """Rough distance in metres from the object's pixel height, or None."""
        real = KNOWN_HEIGHT_M.get(label)
        if real is None or box_h_px <= 0 or frame_h_px <= 0:
            return None
        focal_px = (frame_h_px / 2.0) / math.tan(math.radians(self.vfov_deg) / 2.0)
        return round(min(20.0, max(0.2, real * focal_px / box_h_px)), 2)

    def band_from_metres(self, d):
        if d is None:
            return "unknown"
        if d < self.very_close_m:
            return "very close"
        if d < self.close_m:
            return "close"
        return "far"

    # ------------------------------------------------------------------ fused
    def fuse(self, label, box_px, frame_w, frame_h, depth_norm=None):
        """
        Returns (band, metres_or_None, source).

        Rules
        * An object that fills >= 90% of the frame height is very close, whatever else is
          said (a near object is cut by the frame edges, which breaks size-based estimates).
        * Otherwise a known-size class uses the size prior.
        * Other classes use the depth band.
        * When both exist and disagree by more than one band, the NEARER one is reported
          (an aid should err towards caution).
        """
        x1, y1, x2, y2 = box_px
        box_h = max(0, y2 - y1)
        if frame_h > 0 and box_h / frame_h >= 0.90:
            return "very close", None, "size"

        metres = self.size_prior_m(label, box_h, frame_h)
        size_band = self.band_from_metres(metres)

        depth_band = "unknown"
        if depth_norm is not None:
            depth_band = self.band_from_depth(self.depth_value(depth_norm, box_px, normalized=True))

        order = {"unknown": -1, "far": 0, "close": 1, "very close": 2}
        if size_band != "unknown" and depth_band != "unknown":
            band = size_band if order[size_band] >= order[depth_band] else depth_band
            return band, metres, "size+depth"
        if size_band != "unknown":
            return size_band, metres, "size"
        if depth_band != "unknown":
            return depth_band, None, "depth"
        return "unknown", None, "none"
