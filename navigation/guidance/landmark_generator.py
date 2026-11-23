"""
landmark_generator.py

Utilities for extracting landmark information from navigation nodes.

Landmarks provide additional spatial cues that make navigation
instructions easier to follow, especially for visually impaired users.
"""

from __future__ import annotations

from navigation.models import Node


class LandmarkGenerator:
    """
    Generates landmark descriptions from navigation nodes.
    """

    @staticmethod
    def primary(node: Node) -> str:
        """
        Return the primary landmark associated with a node.

        Parameters
        ----------
        node
            Navigation node.

        Returns
        -------
        str
            Primary landmark or empty string.
        """

        if not node.landmarks:
            return ""

        return node.landmarks[0]

    @staticmethod
    def all(node: Node) -> list[str]:
        """
        Return every landmark associated with the node.

        Parameters
        ----------
        node
            Navigation node.

        Returns
        -------
        list[str]
        """

        return list(node.landmarks)

    @staticmethod
    def has_landmark(node: Node) -> bool:
        """
        Check whether the node has at least one landmark.
        """

        return len(node.landmarks) > 0

    @staticmethod
    def description(node: Node) -> str:
        """
        Return a human-friendly landmark description.

        Examples
        --------
        "Pass the coffee counter."

        "Walk towards the reception desk."

        Returns
        -------
        str
        """

        landmark = LandmarkGenerator.primary(node)

        if not landmark:
            return ""

        return f"Pass the {landmark.lower()}."

    @staticmethod
    def destination_description(node: Node) -> str:
        """
        Generate a landmark description for the destination node.

        Examples
        --------
        "Your destination is beside the projector."

        "Your destination is near the reception desk."

        Returns
        -------
        str
        """

        landmark = LandmarkGenerator.primary(node)

        if not landmark:
            return ""

        return f"Your destination is near the {landmark.lower()}."

    @staticmethod
    def next_landmark(current: Node, next_node: Node) -> str:
        """
        Generate a landmark cue while moving between two nodes.

        Parameters
        ----------
        current
            Current navigation node.

        next_node
            Next node on the route.

        Returns
        -------
        str
        """

        landmark = LandmarkGenerator.primary(next_node)

        if not landmark:
            return ""

        return f"Continue towards the {landmark.lower()}."