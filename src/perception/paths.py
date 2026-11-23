"""Locate project files regardless of the directory the program is started from."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (contains src/)
SRC = ROOT / "src"


def find_file(name: str, *extra: str | Path) -> Path | None:
    """First existing match for ``name`` in: explicit dirs, project root, src/, cwd, models/."""
    candidates = [Path(d) / name for d in extra] + [
        ROOT / name, SRC / name, Path.cwd() / name, ROOT / "models" / name,
    ]
    explicit = Path(name)
    if explicit.is_absolute() and explicit.exists():
        return explicit
    for c in candidates:
        if c.exists():
            return c
    return None


def env(name: str, default, cast=str):
    raw = os.environ.get(f"PERCEPTION_{name}")
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)
