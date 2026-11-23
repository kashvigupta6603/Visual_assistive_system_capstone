"""
apriltag_detector.py

Real-time AprilTag detector using pupil-apriltags.

Responsibilities
----------------
- Receive camera frames
- Detect AprilTags
- Draw detections
- Return structured detection data

This module knows NOTHING about:
- Navigation
- Localization
- Guidance
"""

from __future__ import annotations

import cv2
from pupil_apriltags import Detector


class AprilTagDetector:

    def __init__(
        self,
        families: str = "tag36h11",
    ):

        self._detector = Detector(
            families=families,
            nthreads=4,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=True,
            decode_sharpening=0.25,
        )

    def detect(self, frame):
        """
        Detect AprilTags.

        Parameters
        ----------
        frame : np.ndarray

        Returns
        -------
        list[dict]
        """

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = self._detector.detect(gray)

        results = []

        for detection in detections:

            corners = detection.corners.astype(int)

            center = (
                int(detection.center[0]),
                int(detection.center[1]),
            )

            results.append(
                {
                    "id": int(detection.tag_id),
                    "center": center,
                    "corners": corners,
                }
            )

        return results

    def draw(self, frame, detections):
        """
        Draw detected AprilTags.
        """

        for detection in detections:

            corners = detection["corners"]

            for i in range(4):

                p1 = tuple(corners[i])

                p2 = tuple(corners[(i + 1) % 4])

                cv2.line(
                    frame,
                    p1,
                    p2,
                    (0, 255, 0),
                    2,
                )

            center = detection["center"]

            cv2.circle(
                frame,
                center,
                5,
                (0, 0, 255),
                -1,
            )

            cv2.putText(
                frame,
                f"ID {detection['id']}",
                (center[0] + 10, center[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

        return frame

    @staticmethod
    def tag_ids(detections):
        """
        Return detected tag IDs only.
        """

        return [
            detection["id"]
            for detection in detections
        ]
        