"""
status.py

Freshness classification of the tracked pose.

A pose is only *evidence of where the user was* at the moment a tag was
last seen.  The longer ago that was, the less it says about where the
user is now.  The navigation layer uses this to avoid confident
directional guidance from an out-of-date position (handover §3.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class LocalizationState(str, Enum):

    # No tag has been observed since start / reset.
    NONE = "none"

    # A tag was observed recently.
    FRESH = "fresh"

    # Last tag observation is older than ``pose_fresh_seconds``.
    STALE = "stale"

    # Older than ``pose_lost_seconds``: relocalization is required.
    LOST = "lost"

    @property
    def usable(self) -> bool:
        """Guidance may be given (possibly with a caveat)."""
        return self in {LocalizationState.FRESH, LocalizationState.STALE}


@dataclass(frozen=True, slots=True)
class LocalizationStatus:

    state: LocalizationState

    # Seconds since the last accepted tag observation (None if never).
    age: float | None

    node_id: str | None = None

    floor: int | None = None
