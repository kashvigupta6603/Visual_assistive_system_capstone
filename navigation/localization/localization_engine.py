"""
localization_engine.py

High-level localization engine.

This module coordinates:

- TagDatabase
- PoseEstimator
- AprilTagLocalizer
- Tracker

and provides a single interface for obtaining the user's current pose.
"""

from __future__ import annotations

from pathlib import Path
from navigation.config import NavigationConfig

from navigation.models import Pose
from navigation.models import Graph

from navigation.localization.tag_database import TagDatabase
from navigation.localization.pose_estimator import PoseEstimator
from navigation.localization.apriltag_localizer import AprilTagLocalizer
from navigation.localization.tracker import Tracker
from navigation.localization.status import (
    LocalizationState,
    LocalizationStatus,
)

class LocalizationEngine:
    """
    High-level indoor localization engine.
    """

    def __init__(
        self,
        apriltag_file: str | Path,
        graph: Graph,
        config: NavigationConfig | None = None,
        clock=None,
    ) -> None:
        """
        Initialize the localization pipeline.
        """
        
        self._config = config or NavigationConfig()
        self._database = TagDatabase(
            apriltag_file=apriltag_file,
            graph=graph,
        )

        self._estimator = PoseEstimator(
            self._database,
        )

        self._localizer = AprilTagLocalizer(
            self._estimator,
        )

        self._graph = graph

        tracker_args = {
            "config": self._config,
            "hop_distance": self._hop_distance,
        }

        if clock is not None:
            tracker_args["clock"] = clock

        self._tracker = Tracker(**tracker_args)

    # ---------------------------------------------------------

    def _hop_distance(
        self,
        source: str,
        destination: str,
    ) -> int | None:
        """
        Number of graph edges between two nodes (breadth-first search,
        bounded by ``max_tag_skip_hops``), or ``None``.
        """

        limit = self._config.max_tag_skip_hops

        frontier = {source}
        seen = {source}

        for hops in range(1, limit + 1):

            nxt: set[str] = set()

            for node_id in frontier:
                for edge in self._graph.adjacency.get(node_id, []):

                    if edge.destination in seen:
                        continue

                    if edge.destination == destination:
                        return hops

                    seen.add(edge.destination)
                    nxt.add(edge.destination)

            frontier = nxt

        return None

    # ---------------------------------------------------------

    def localize(
        self,
        detected_tags: list[int],
        heading: float = 0.0,
    ) -> Pose | None:
        """
        Localize the user.

        Parameters
        ----------
        detected_tags
            List of detected AprilTag IDs.

        heading
            Estimated heading in degrees.

        Returns
        -------
        Pose | None
        """

        pose = self._localizer.localize(
            detected_tags=detected_tags,
            heading=heading,
        )

        if pose is None:
            return self._tracker.current_pose

        return self._tracker.update(pose)

    # ---------------------------------------------------------

    @property
    def current_pose(self) -> Pose | None:
        """
        Return the current tracked pose.
        """

        return self._tracker.current_pose

    # ---------------------------------------------------------

    def reset(self) -> None:
        """
        Reset localization state.
        """

        self._tracker.reset()

    # ---------------------------------------------------------

    def is_localized(self) -> bool:
        """
        Check whether localization has been established.
        """

        return self._tracker.has_pose()

    # ---------------------------------------------------------

    def status(self) -> LocalizationStatus:
        """
        Freshness of the tracked pose.

        ``localize()`` keeps returning the last known pose when no tag
        is visible (that is what lets guidance continue); this method
        tells callers how much to trust it.
        """

        pose = self._tracker.current_pose
        age = self._tracker.age()

        if pose is None or age is None:
            return LocalizationStatus(
                state=LocalizationState.NONE,
                age=None,
            )

        if age <= self._config.pose_fresh_seconds:
            state = LocalizationState.FRESH
        elif age <= self._config.pose_lost_seconds:
            state = LocalizationState.STALE
        else:
            state = LocalizationState.LOST

        return LocalizationStatus(
            state=state,
            age=age,
            node_id=pose.node.id,
            floor=pose.floor,
        )

    # ---------------------------------------------------------

    @property
    def database(self) -> TagDatabase:
        """
        Access the AprilTag database.
        """

        return self._database

    # ---------------------------------------------------------

    @property
    def tracker(self) -> Tracker:
        """
        Access the pose tracker.
        """

        return self._tracker