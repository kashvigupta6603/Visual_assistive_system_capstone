"""
tracker.py

Pose tracking and stabilization for indoor localization.

The Tracker maintains the latest estimated pose, filters out
unrealistic localization jumps, and records *when* the pose was last
confirmed by a real observation so callers can tell a fresh pose from a
stale one.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from navigation.models import Pose
from navigation.config import NavigationConfig


class Tracker:
    """
    Tracks and smooths user localization.
    """

    def __init__(
        self,
        config: NavigationConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        hop_distance: Callable[[str, str], int | None] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        config
            Navigation configuration.

        clock
            Monotonic time source (injectable for tests).

        hop_distance
            Optional ``(node_a, node_b) -> hops`` function over the
            navigation graph (``None`` if unreachable).  Lets the tracker
            accept a tag that is a graph neighbour of the current node
            even when its straight-line distance looks large.
        """
        self._config = config or NavigationConfig()
        self._clock = clock
        self._hop_distance = hop_distance

        self._current_pose: Pose | None = None
        self._previous_pose: Pose | None = None

        # Time of the last *accepted* observation.
        self._last_update: float | None = None

        # Pending far-away candidate (node id, consecutive sightings).
        self._candidate_node: str | None = None
        self._candidate_count: int = 0

    # ---------------------------------------------------------

    @property
    def current_pose(self) -> Pose | None:
        """
        Return the current pose.
        """

        return self._current_pose

    # ---------------------------------------------------------

    @property
    def previous_pose(self) -> Pose | None:
        """
        Return the previous pose.
        """

        return self._previous_pose

    # ---------------------------------------------------------

    def age(self) -> float | None:
        """
        Seconds since the pose was last confirmed by an observation,
        or ``None`` if no pose exists.
        """

        if self._last_update is None:
            return None

        return max(0.0, self._clock() - self._last_update)

    # ---------------------------------------------------------

    def update(
        self,
        pose: Pose,
    ) -> Pose:
        """
        Update the tracked pose.

        A single observation that implies an unrealistic jump is
        ignored.  The same far-away observation repeated
        ``jump_confirmations`` times in a row is accepted, because a
        tag that keeps being read is far more likely to be right than
        the stale pose.
        """

        if self._current_pose is None:

            self._accept(pose)

            return pose

        if pose.node.id == self._current_pose.node.id:

            # Same place re-observed: refresh time, drop candidates.
            self._current_pose = pose
            self._last_update = self._clock()
            self._reset_candidate()

            return self._current_pose

        if self._is_valid_transition(
            self._current_pose,
            pose,
        ):

            self._accept(pose)

            return self._current_pose

        # Suspicious jump -> require confirmation.
        if self._candidate_node == pose.node.id:
            self._candidate_count += 1
        else:
            self._candidate_node = pose.node.id
            self._candidate_count = 1

        if self._candidate_count >= self._config.jump_confirmations:

            self._accept(pose)

        return self._current_pose

    # ---------------------------------------------------------

    def _accept(self, pose: Pose) -> None:

        self._previous_pose = self._current_pose
        self._current_pose = pose
        self._last_update = self._clock()
        self._reset_candidate()

    def _reset_candidate(self) -> None:

        self._candidate_node = None
        self._candidate_count = 0

    # ---------------------------------------------------------

    def reset(self) -> None:
        """
        Reset the tracker.
        """

        self._current_pose = None
        self._previous_pose = None
        self._last_update = None
        self._reset_candidate()

    # ---------------------------------------------------------

    def has_pose(self) -> bool:
        """
        Check whether a pose has been tracked.
        """

        return self._current_pose is not None

    # ---------------------------------------------------------

    def movement_distance(self) -> float:
        """
        Distance moved since the previous update.
        """

        if (
            self._previous_pose is None
            or self._current_pose is None
        ):
            return 0.0

        return math.hypot(
            self._current_pose.x - self._previous_pose.x,
            self._current_pose.y - self._previous_pose.y,
        )

    # ---------------------------------------------------------

    def _is_valid_transition(
        self,
        previous: Pose,
        current: Pose,
    ) -> bool:
        """
        Validate a localization update.
        """
        if (
            self._config.strict_jump_filter
            and self._hop_distance is not None
        ):
            hops = self._hop_distance(
                previous.node.id,
                current.node.id,
            )
            return (
                hops is not None
                and hops <= self._config.max_tag_skip_hops
            )
        # Different floors are always accepted.
        # The navigation engine will decide
        # whether this makes sense.

        if previous.floor != current.floor:
            return True

        if self._hop_distance is not None:

            hops = self._hop_distance(
                previous.node.id,
                current.node.id,
            )

            if (
                hops is not None
                and hops <= self._config.max_tag_skip_hops
            ):
                return True

        distance = math.hypot(
            current.x - previous.x,
            current.y - previous.y,
        )

        return (
            distance
            <= self._config.max_jump_distance
        )
