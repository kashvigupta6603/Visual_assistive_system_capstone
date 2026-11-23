import numpy as np


class DistanceEstimator:
    """
    Converts a MiDaS *relative inverse-depth* map into coarse categories.

    IMPORTANT - what these categories are and are not
    -------------------------------------------------
    MiDaS_small returns relative inverse depth with an arbitrary scale
    (values are typically in the hundreds/thousands, not 0..1).  The
    original thresholds (0.6 / 0.3) assumed a 0..1 map, which made every
    object "very close".  The map is therefore normalised per frame
    (2nd-98th percentile -> 0..1) before the thresholds are applied.

    Consequence: categories are RELATIVE WITHIN ONE FRAME.  They are not
    metric distances and are not calibrated.  Callers must not present
    them to the user as measured distances; ``assistive.safety`` also
    requires the object to fill a large part of the frame before it
    raises a "very close" warning.
    """

    VERY_CLOSE = 0.75
    CLOSE = 0.45

    @staticmethod
    def normalize(depth_map):
        depth = np.asarray(depth_map, dtype=np.float32)

        if depth.size == 0:
            return depth

        lo, hi = np.percentile(depth, [2, 98])

        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
            return np.zeros_like(depth)

        return np.clip((depth - lo) / (hi - lo), 0.0, 1.0)

    def get_distance_category(self, depth_value):
        if depth_value > self.VERY_CLOSE:
            return "very close"
        elif depth_value > self.CLOSE:
            return "close"
        else:
            return "far"

    def estimate(self, depth_map, bbox, normalized=False):
        """
        depth_map : raw MiDaS output (or an already normalised map when
                    ``normalized=True``; pass a pre-normalised map when
                    estimating several boxes from the same frame).
        """
        x1, y1, x2, y2 = bbox

        h, w = depth_map.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))

        region = depth_map[y1:y2, x1:x2]

        if region.size == 0:
            return "unknown"

        if not normalized:
            depth_map = self.normalize(depth_map)
            region = depth_map[y1:y2, x1:x2]

        # median is robust to background pixels inside the box
        depth_value = float(np.median(region))

        return self.get_distance_category(depth_value)
