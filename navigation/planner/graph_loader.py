"""
graph_loader.py

Loads JSON map files and converts them into Graph objects.

This module isolates JSON parsing from the navigation logic.
Future map formats (database, YAML, etc.) can be added here
without modifying planners.
"""

from __future__ import annotations

import json
from pathlib import Path

from navigation.models import Graph
from navigation.models import Node
from navigation.models import Edge
from navigation.models import EdgeType


def resolve_case_insensitive(base: Path, *parts: str) -> Path:
    """
    Resolve ``base / parts`` ignoring letter case of each component.

    The map folders are lower-case (``tiet/csed``) while callers use
    ``"TIET"``.  Windows and macOS file systems hide that difference;
    Linux (and therefore the DGX server) does not.  An exact match is
    always preferred.
    """

    current = Path(base)

    for part in parts:

        exact = current / part

        if exact.exists():
            current = exact
            continue

        match = None

        if current.is_dir():
            for child in current.iterdir():
                if child.name.lower() == part.lower():
                    match = child
                    break

        current = match if match is not None else exact

    return current


def resolve_path(path: str | Path) -> Path:
    """
    Case-insensitive resolution of a complete path (see
    :func:`resolve_case_insensitive`).  Returns the input unchanged when
    it already exists.
    """

    path = Path(path)

    if path.exists():
        return path

    parts = path.parts

    if path.is_absolute():
        return resolve_case_insensitive(Path(parts[0]), *parts[1:])

    return resolve_case_insensitive(Path("."), *parts)


class GraphLoader:
    """
    Loads building maps stored as JSON.
    """

    def __init__(self, maps_directory: str | Path):

        self.maps_directory = Path(maps_directory)

    def _path(self, campus: str, building: str, filename: str) -> Path:

        return resolve_case_insensitive(
            self.maps_directory, campus, building, filename
        )

    def load_floor(
        self,
        campus: str,
        building: str,
        floor_file: str,
    ) -> Graph:
        """
        Load one floor into a Graph object.
        """

        file_path = self._path(campus, building, floor_file)

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        floor_data = data["floor"]

        graph = Graph(
            building=building,
        )

        # --------------------------
        # Nodes
        # --------------------------

        for node_data in floor_data["nodes"]:

            node = Node(
                id=node_data["id"],
                name=node_data["name"],
                floor=floor_data["id"],
                x=node_data["coordinates"]["x"],
                y=node_data["coordinates"]["y"],
                node_type=node_data["type"],
                context=node_data.get("context", []),
                landmarks=node_data.get("landmarks", []),
                accessible=node_data.get("accessible", True),
            )

            graph.nodes[node.id] = node

        # --------------------------
        # Edges
        # --------------------------

        for edge_data in floor_data["edges"]:

            edge = Edge(
                source=edge_data["source"],
                destination=edge_data["destination"],
                distance=edge_data["distance"],
                bidirectional=edge_data["bidirectional"],
                edge_type=EdgeType(edge_data["type"]),
            )

            graph.edges.append(edge)

            graph.adjacency.setdefault(edge.source, []).append(edge)

            if edge.bidirectional:

                reverse = Edge(
                    source=edge.destination,
                    destination=edge.source,
                    distance=edge.distance,
                    bidirectional=True,
                    edge_type=edge.edge_type,
                )

                graph.adjacency.setdefault(
                    reverse.source,
                    [],
                ).append(reverse)
            
        return graph    

    def load_building(
        self,
        campus: str,
        building: str,
    ) -> Graph:
        """
        Load every floor of a building.
        """

        building_file = self._path(campus, building, "building.json")

        with open(building_file, "r", encoding="utf-8") as file:
            building_data = json.load(file)

        building_graph = Graph(
            building=building,
        )

        for floor in building_data["building"]["floors"]:
        
            graph = self.load_floor(
                campus,
                building,
                floor["file"],
            )

            building_graph.nodes.update(
                graph.nodes
            )

            building_graph.edges.extend(
                graph.edges
            )

            for node_id, neighbors in graph.adjacency.items():

                building_graph.adjacency.setdefault(
                    node_id,
                    [],
                ).extend(neighbors)

        # ----------------------------------
        # Vertical Connections
        # ----------------------------------

        for connection in building_data["building"].get(
            "vertical_connections",
            [],
        ):

            edge = Edge(
                source=connection["source"],
                destination=connection["destination"],
                distance=connection.get("distance", 0.0),
                bidirectional=connection.get(
                    "bidirectional",
                    True,
                ),
                edge_type=EdgeType(connection["type"]),
            )

            building_graph.edges.append(edge)

            building_graph.adjacency.setdefault(
                edge.source,
                [],
            ).append(edge)

            if edge.bidirectional:

                reverse = Edge(
                    source=edge.destination,
                    destination=edge.source,
                    distance=edge.distance,
                    bidirectional=True,
                    edge_type=edge.edge_type,
                )

                building_graph.adjacency.setdefault(
                    reverse.source,
                    [],
                ).append(reverse)
                
        self._attach_aliases(campus, building, building_graph)

        return building_graph

    # ------------------------------------------------------------------

    def _attach_aliases(
        self,
        campus: str,
        building: str,
        graph: Graph,
    ) -> None:
        """
        Load ``aliases.json`` and store the spoken names on each node.

        Alias entries that point to unknown node ids are ignored here;
        ``tests/assistive/test_map_integrity.py`` reports them.
        """

        alias_file = self._path(campus, building, "aliases.json")

        if not alias_file.exists():
            return

        with open(alias_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        for node_id, names in data.get("aliases", {}).items():

            node = graph.nodes.get(node_id)

            if node is None:
                continue

            for name in names:
                if name not in node.aliases:
                    node.aliases.append(name)
