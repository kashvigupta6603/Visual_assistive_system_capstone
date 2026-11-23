"""
pose_estimator.py

Utilities for estimating the user's pose from detected AprilTags.

This module converts detected AprilTag IDs into navigation Pose
objects using the TagDatabase.
"""

from __future__ import annotations

import time

from navigation.models import Pose
from navigation.localization.tag_database import TagDatabase


class PoseEstimator:
    """
    Estimates the user's pose from detected AprilTags.
    """

    def __init__(
        self,
        database: TagDatabase,
    ) -> None:

        self._database = database

    # ---------------------------------------------------------

    def estimate(
        self,
        tag_id: int,
        heading: float = 0.0,
        confidence: float = 1.0,
    ) -> Pose:
        """
        Estimate the user's pose from a detected AprilTag.

        Parameters
        ----------
        tag_id
            Detected AprilTag ID.

        heading
            User heading in degrees.

        confidence
            Localization confidence.

        Returns
        -------
        Pose
        """

        node = self._database.get_node(tag_id)

        return Pose(
            node=node,
            floor=node.floor,
            x=node.x,
            y=node.y,
            heading=heading,
            confidence=confidence,
            timestamp=time.time(),
        )

    # ---------------------------------------------------------

    def can_estimate(self, tag_id: int) -> bool:
        """
        True when ``tag_id`` is registered in the tag database *and* its
        node exists in the graph.
        """

        if not self._database.tag_exists(tag_id):
            return False

        return self._database.get_node_id(tag_id) in self._database.graph.nodes

    # ---------------------------------------------------------

    def estimate_from_node(
        self,
        node_id: str,
        heading: float = 0.0,
        confidence: float = 1.0,
    ) -> Pose:
        """
        Build a pose directly from a node ID.

        Useful for testing or simulated localization.
        """

        node = self._database.graph.nodes[node_id]

        return Pose(
            node=node,
            floor=node.floor,
            x=node.x,
            y=node.y,
            heading=heading,
            confidence=confidence,
            timestamp=time.time(),
        )