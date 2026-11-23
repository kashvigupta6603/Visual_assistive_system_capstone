"""
assistive - integration layer that joins Team 1 (perception, voice) and
Team 2 (localization, planning, guidance) into one pipeline and serves
the browser frontend.

Nothing in here re-implements either team's algorithms; it orchestrates
them behind explicit contracts (see ``contracts.py``).
"""

__version__ = "1.0.0"
