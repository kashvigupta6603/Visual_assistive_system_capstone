"""
config.py - runtime configuration of the integrated system.

Every value can be overridden with an ``ASSISTIVE_*`` environment
variable so the same code runs on the DGX (full models) and on a laptop
(lite mode) without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default, cast=str):
    raw = os.environ.get(f"ASSISTIVE_{name}")
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass
class AssistiveConfig:

    # ---- map -------------------------------------------------------------
    campus: str = "TIET"
    building: str = "csed"
    maps_root: Path = ROOT / "navigation" / "maps"

    # ---- perception ------------------------------------------------------
    # auto : use Team 1 models when importable, otherwise lite
    # full : require Team 1 models (components that fail are reported)
    # lite : AprilTag localization + frame-quality checks only
    mode: str = "auto"
    perception_interval: float = 0.4      # seconds between model runs
    use_clip_verifier: bool = False       # see src/vqa/clip_verifier.py
    use_depth: bool = True
    use_faces: bool = True

    # ---- frame quality ---------------------------------------------------
    low_light_brightness: float = 60.0    # mean gray level (0-255)
    blur_variance: float = 35.0           # variance of Laplacian

    # ---- safety ----------------------------------------------------------
    warning_cooldown: float = 5.0         # s between identical warnings
    obstacle_min_height_frac: float = 0.35
    obstacle_min_confidence: float = 0.45

    # ---- voice -----------------------------------------------------------
    hindi_model_path: str = "models/vosk-model-hi-0.22"
    english_model_path: str = "models/vosk-model-en-us-0.22"
    voice_emotion: bool = False           # run emotion/user-state models
    voice_enabled: bool = True

    # ---- misc ------------------------------------------------------------
    allow_simulation: bool = True         # /api/simulate/tag (labelled)
    pending_choice_timeout: float = 30.0  # s to answer "which one?"
    event_buffer: int = 300

    host: str = "0.0.0.0"
    port: int = 5000

    @classmethod
    def from_env(cls) -> "AssistiveConfig":
        c = cls()
        c.campus = _env("CAMPUS", c.campus)
        c.building = _env("BUILDING", c.building)
        c.maps_root = Path(_env("MAPS_ROOT", str(c.maps_root)))
        c.building = _env("ASSISTIVE_BUILDING", c.building)
        c.mode = _env("MODE", c.mode)
        c.perception_interval = _env("PERCEPTION_INTERVAL", c.perception_interval, float)
        c.use_clip_verifier = _env("USE_CLIP", c.use_clip_verifier, bool)
        c.use_depth = _env("USE_DEPTH", c.use_depth, bool)
        c.use_faces = _env("USE_FACES", c.use_faces, bool)
        c.hindi_model_path = _env("HINDI_MODEL", c.hindi_model_path)
        c.english_model_path = _env("ENGLISH_MODEL", c.english_model_path)
        c.voice_emotion = _env("VOICE_EMOTION", c.voice_emotion, bool)
        c.voice_enabled = _env("VOICE", c.voice_enabled, bool)
        c.allow_simulation = _env("ALLOW_SIMULATION", c.allow_simulation, bool)
        c.host = _env("HOST", c.host)
        c.port = _env("PORT", c.port, int)
        return c
