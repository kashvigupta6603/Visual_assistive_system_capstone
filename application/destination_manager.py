"""
destination_manager.py

Previously an empty placeholder.  Destination handling lives in
``navigation.destinations`` (so both the CLI and the web server share it);
this module re-exports it for the application layer.
"""

from navigation.destinations import (  # noqa: F401
    Candidate,
    DestinationResolver,
    Resolution,
)

__all__ = ["Candidate", "DestinationResolver", "Resolution"]
