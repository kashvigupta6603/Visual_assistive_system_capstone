"""
graph_utils.py

Utility functions for working with navigation graphs.

These functions provide a clean abstraction over the Graph model,
allowing path planning algorithms to remain independent of the
underlying graph representation.
"""

from __future__ import annotations

from typing import List

from navigation.models import Edge
from navigation.models import Graph
from navigation.models import Node


class GraphUtils:
    """Helper methods for graph traversal."""

    @staticmethod
    def get_node(graph: Graph, node_id: str) -> Node:
        """
        Return a node by ID.

        Raises
        ------
        KeyError
            If the node does not exist.
        """

        if node_id not in graph.nodes:
            raise KeyError(f"Unknown node: {node_id}")

        return graph.nodes[node_id]

    @staticmethod
    def node_exists(graph: Graph, node_id: str) -> bool:
        """Check whether a node exists."""

        return node_id in graph.nodes

    @staticmethod
    def neighbors(graph: Graph, node_id: str):

        return graph.adjacency.get(node_id, [])

    @staticmethod
    def edge_distance(graph: Graph,
                      source: str,
                      destination: str) -> float:
        """
        Return the distance between two directly connected nodes.
        """

        for edge in graph.edges:

            if edge.source == source and edge.destination == destination:
                return edge.distance

            if (
                edge.bidirectional
                and edge.source == destination
                and edge.destination == source
            ):
                return edge.distance

        raise ValueError(
            f"No edge between {source} and {destination}"
        )

    @staticmethod
    def get_edge( 
        graph: Graph,
        source: str,
        destination: str,
    ) -> Edge:
        """
        Return the edge connecting two adjacent nodes.
        """

        for edge in graph.edges:

            if (
                edge.source == source
                and edge.destination == destination
            ):
                return edge

            if (
                edge.bidirectional
                and edge.source == destination
                and edge.destination == source
            ):
                return edge

        raise ValueError(
            f"No edge between {source} and {destination}"
        )
    
    @staticmethod
    def number_of_nodes(graph: Graph) -> int:
        """Return total node count."""

        return len(graph.nodes)

    @staticmethod
    def number_of_edges(graph: Graph) -> int:
        """Return total edge count."""

        return len(graph.edges)

    @staticmethod
    def get_all_nodes(graph: Graph):
        """Return iterable of nodes."""

        return graph.nodes.values()