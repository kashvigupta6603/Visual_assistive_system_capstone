"""
tag_database.py

Database interface for AprilTag metadata.

This module loads the apriltags.json file and provides
fast lookup utilities for localization.
"""

from __future__ import annotations

import json
from pathlib import Path

from navigation.models import Node
from navigation.planner.graph_utils import GraphUtils
from navigation.models import Graph
from navigation.planner.graph_loader import resolve_path

class TagDatabase:
    """
    AprilTag metadata database.

    Maps detected AprilTag IDs to navigation nodes.
    """

    def __init__(
        self,
        apriltag_file: str | Path,
        graph: Graph,
    ) -> None:

        self._tags: dict[int, dict] = {}

        self._graph = graph

        self._load(apriltag_file)

    # ---------------------------------------------------------

    def _load(
        self,
        apriltag_file: str | Path,
    ) -> None:
        """
        Load AprilTag metadata.
        """

        path = resolve_path(apriltag_file)

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        for tag in data["tags"]:

            self._tags[int(tag["id"])] = tag

    # ---------------------------------------------------------

    def tag_exists(
        self,
        tag_id: int,
    ) -> bool:
        """
        Check whether a tag exists.
        """

        return tag_id in self._tags

    # ---------------------------------------------------------

    def get_tag(
        self,
        tag_id: int,
    ) -> dict:
        """
        Return raw tag information.
        """

        if not self.tag_exists(tag_id):
            raise KeyError(f"Unknown AprilTag {tag_id}")

        return self._tags[tag_id]

    # ---------------------------------------------------------

    def get_node_id(
        self,
        tag_id: int,
    ) -> str:
        """
        Return the node ID associated with a tag.
        """

        return self.get_tag(tag_id)["node"]

    # ---------------------------------------------------------

    def get_floor(
        self,
        tag_id: int,
    ) -> int:
        """
        Return the floor containing the tag.
        """

        return self.get_tag(tag_id)["floor"]

    # ---------------------------------------------------------

    def get_position(
        self,
        tag_id: int,
    ) -> tuple[float, float]:
        """
        Return the map position of the tag.
        """

        tag = self.get_tag(tag_id)

        return (
            float(tag["x"]),
            float(tag["y"]),
        )

    # ---------------------------------------------------------

    def get_node(
        self,
        tag_id: int,
    ) -> Node:
        """
        Return the navigation node associated with the tag.
        """

        node_id = self.get_node_id(tag_id)

        return GraphUtils.get_node(
            self._graph,
            node_id,
        )

    # ---------------------------------------------------------

    @property
    def graph(self):
        return self._graph