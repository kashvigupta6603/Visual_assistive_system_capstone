"""
context_generator.py

Utilities for generating contextual and safety messages from
navigation nodes.

Context messages provide useful information about the user's
surroundings without affecting route planning.
"""

from __future__ import annotations

from navigation.models import Node


class ContextGenerator:
    """
    Generates contextual navigation messages.
    """

    @staticmethod
    def primary(node: Node) -> str:
        """
        Return the primary context message.

        Parameters
        ----------
        node
            Navigation node.

        Returns
        -------
        str
            Primary context message or empty string.
        """

        if not node.context:
            return ""

        return node.context[0]

    @staticmethod
    def all(node: Node) -> list[str]:
        """
        Return every context message associated with a node.

        Parameters
        ----------
        node
            Navigation node.

        Returns
        -------
        list[str]
        """

        return list(node.context)

    @staticmethod
    def has_context(node: Node) -> bool:
        """
        Check whether the node contains context information.
        """

        return len(node.context) > 0

    @staticmethod
    def safety_message(node: Node) -> str:
        """
        Return a safety-related context message.

        Returns
        -------
        str
        """

        if not node.context:
            return ""

        for message in node.context:

            lower = message.lower()

            if any(
                keyword in lower
                for keyword in (
                    "slippery",
                    "handrail",
                    "stairs",
                    "elevator",
                    "lift",
                    "wet",
                    "careful",
                    "caution",
                    "warning",
                )
            ):
                return message

        return ""

    @staticmethod
    def general_message(node: Node) -> str:
        """
        Return a general informational message.

        Returns
        -------
        str
        """

        if not node.context:
            return ""

        safety = ContextGenerator.safety_message(node)

        for message in node.context:

            if message != safety:
                return message

        return ""

    @staticmethod
    def combine(node: Node) -> str:
        """
        Combine all context messages into a single sentence.

        Returns
        -------
        str
        """

        if not node.context:
            return ""

        return " ".join(node.context)