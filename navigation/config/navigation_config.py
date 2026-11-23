"""
navigation_config.py

Global configuration for the indoor navigation system.

All navigation modules should obtain configurable values
from this class instead of using hardcoded constants.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class NavigationConfig:
    """
    Global navigation configuration.
    """

    # ---------------------------------------------------------
    # Planner
    # ---------------------------------------------------------

    walking_speed: float = 1.2          # meters / second

    # ---------------------------------------------------------
    # Localization
    # ---------------------------------------------------------

    max_jump_distance: float = 5.0      # meters

    # A tag that implies a jump larger than ``max_jump_distance`` is only
    # accepted after being seen this many times in a row.  Tags in the CSED
    # map are up to ~9 m apart, so a hard reject would strand the user.
    jump_confirmations: int = 3

    # A tag within this many graph hops of the current node is a plausible
    # next/skipped tag and is accepted immediately.
    max_tag_skip_hops: int = 2
        # Strict mode: a tag is accepted at once ONLY if it is within
    # max_tag_skip_hops graph hops of the current node. Anything else
    # (other floor, near in metres but far in the graph) needs
    # jump_confirmations sightings in a row.
    strict_jump_filter: bool = True

    # Pose freshness (seconds since the last real tag observation).
    #   age <= pose_fresh_seconds  -> FRESH  (guidance allowed)
    #   age <= pose_lost_seconds   -> STALE  (guidance flagged as unverified)
    #   otherwise                  -> LOST   (ask the user to find a tag)
    pose_fresh_seconds: float = 8.0
    pose_lost_seconds: float = 30.0

    localization_timeout: float = 2.0   # seconds

    # ---------------------------------------------------------
    # Guidance
    # ---------------------------------------------------------

    instruction_repeat_distance: float = 2.0

    enable_landmarks: bool = True

    enable_context: bool = True

    # ---------------------------------------------------------
    # Navigation
    # ---------------------------------------------------------

    max_node_deviation: int = 1

    max_reroutes: int = 10