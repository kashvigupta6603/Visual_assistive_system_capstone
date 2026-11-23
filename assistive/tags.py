"""
tags.py - AprilTag detection for frames received over HTTP.

Prefers ``pupil-apriltags`` (what Team 2 used in ``vision/``) and falls
back to OpenCV's built-in AprilTag dictionary so the system still
localizes on machines where pupil-apriltags cannot be installed.
Both decode the same ``tag36h11`` family used by ``apriltags.json``.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from assistive.contracts import TagObservation


# The pupil-apriltags detector wraps a C object that is neither safe to call
# from several threads nor reliable to create/destroy repeatedly (this
# crashed the test-suite intermittently).  Keep ONE per (process, family)
# for the life of the process and serialise every detection.
_PUPIL_CACHE: dict[str, object] = {}
_DETECT_LOCK = threading.Lock()


class TagDetector:

    def __init__(self, family: str = "tag36h11") -> None:

        self.family = family
        self.backend = "none"
        self.error: str | None = None
        self._pupil = None
        self._aruco = None

        try:
            from pupil_apriltags import Detector

            with _DETECT_LOCK:
                if family not in _PUPIL_CACHE:
                    _PUPIL_CACHE[family] = Detector(
                        families=family,
                        nthreads=1,
                        quad_decimate=1.0,
                        refine_edges=True,
                        decode_sharpening=0.25,
                    )
            self._pupil = _PUPIL_CACHE[family]
            self.backend = "pupil-apriltags"
            return
        except Exception as exc:                       # noqa: BLE001
            self.error = f"pupil-apriltags unavailable: {exc}"

        try:
            dictionary = cv2.aruco.getPredefinedDictionary(
                cv2.aruco.DICT_APRILTAG_36h11
            )
            self._aruco = cv2.aruco.ArucoDetector(
                dictionary, cv2.aruco.DetectorParameters()
            )
            self.backend = "opencv-aruco"
        except Exception as exc:                       # noqa: BLE001
            self.error = f"{self.error}; opencv aruco unavailable: {exc}"

    @property
    def available(self) -> bool:
        return self.backend != "none"

    # ---------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[TagObservation]:

        if not self.available or frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame
        )

        raw: list[tuple[int, np.ndarray]] = []

        with _DETECT_LOCK:
            if self._pupil is not None:
                for d in self._pupil.detect(gray):
                    raw.append((int(d.tag_id), np.asarray(d.corners, float)))
            else:
                corners, ids, _ = self._aruco.detectMarkers(gray)
                if ids is not None:
                    for c, i in zip(corners, ids.flatten()):
                        raw.append((int(i), c.reshape(4, 2).astype(float)))

        out: list[TagObservation] = []

        for tag_id, corners in raw:
            norm = [[float(x) / w, float(y) / h] for x, y in corners]
            cx = float(np.mean([p[0] for p in norm]))
            cy = float(np.mean([p[1] for p in norm]))
            out.append(
                TagObservation(
                    tag_id=tag_id,
                    center=[cx, cy],
                    corners=norm,
                    backend=self.backend,
                )
            )

        return out
