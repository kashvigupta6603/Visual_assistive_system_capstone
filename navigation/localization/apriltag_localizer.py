"""
apriltag_localizer.py

AprilTag-based localization.

This module converts one or more detected AprilTags into an estimated
user pose using the PoseEstimator.
"""

from __future__ import annotations

from navigation.models import Pose
from navigation.localization.pose_estimator import PoseEstimator


class AprilTagLocalizer:
    """
    Localizes the user using detected AprilTags.
    """

    def __init__(
        self,
        estimator: PoseEstimator,
    ) -> None:

        self._estimator = estimator

    # ---------------------------------------------------------

    def localize(
        self,
        detected_tags: list[int],
        heading: float = 0.0,
    ) -> Pose | None:
        """
        Estimate the user's pose from detected AprilTags.

        Parameters
        ----------
        detected_tags
            List of detected AprilTag IDs.

        heading
            Estimated user heading.

        Returns
        -------
        Pose | None
        """

        # Unknown ids (stray tags, misreads) must never crash the
        # pipeline; they simply provide no localization.
        detected_tags = [
            tag for tag in detected_tags
            if self._estimator.can_estimate(tag)
        ]

        if not detected_tags:
            return None

        # -----------------------------------------------------
        # Current strategy:
        #
        # Use the first detected tag.
        #
        # Future versions can:
        # - choose the highest confidence tag
        # - fuse multiple tags
        # - estimate camera pose
        # - perform SLAM
        # -----------------------------------------------------

        tag_id = detected_tags[0]

        return self._estimator.estimate(
            tag_id=tag_id,
            heading=heading,
            confidence=1.0,
        )

    # ---------------------------------------------------------

    def localize_single(
        self,
        tag_id: int,
        heading: float = 0.0,
    ) -> Pose:
        """
        Localize using a single detected tag.
        """

        return self._estimator.estimate(
            tag_id=tag_id,
            heading=heading,
            confidence=1.0,
        )

    # ---------------------------------------------------------

    def can_localize(
        self,
        detected_tags: list[int],
    ) -> bool:
        """
        Check whether localization is possible.
        """

        return any(
            self._estimator.can_estimate(tag)
            for tag in detected_tags
        )