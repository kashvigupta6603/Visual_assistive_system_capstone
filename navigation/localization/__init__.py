"""
localization

Indoor localization package.

This package is responsible for estimating the user's current
location inside a building using AprilTags (and future localization
technologies).

Responsibilities
----------------
- AprilTag database access
- Pose estimation
- AprilTag-based localization
- Localization tracking and smoothing
- High-level localization engine

This package intentionally does NOT perform:
- Path planning
- Route guidance
- Speech generation
- Navigation decision making

Those responsibilities belong to the planner, guidance,
and engine packages.
"""

from navigation.localization.tag_database import TagDatabase
from navigation.localization.pose_estimator import PoseEstimator
from navigation.localization.apriltag_localizer import AprilTagLocalizer
from navigation.localization.tracker import Tracker
from navigation.localization.localization_engine import LocalizationEngine
from navigation.localization.status import (
    LocalizationState,
    LocalizationStatus,
)

__all__ = [
    "TagDatabase",
    "PoseEstimator",
    "AprilTagLocalizer",
    "Tracker",
    "LocalizationEngine",
    "LocalizationState",
    "LocalizationStatus",
]