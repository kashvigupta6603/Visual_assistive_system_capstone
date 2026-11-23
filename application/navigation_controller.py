"""
navigation_controller.py

Main application controller.

Responsibilities
----------------
- Load navigation components
- Manage camera
- Manage localization
- Start navigation
- Run the main application loop

This file DOES NOT:
- Compute routes
- Detect emotions
- Understand speech
- Generate navigation instructions

Those responsibilities belong to other modules.
"""

from __future__ import annotations

from pathlib import Path

from navigation.destinations import DestinationResolver
from navigation.planner.graph_loader import GraphLoader
from navigation.planner.dijkstra import DijkstraPlanner

from navigation.localization.localization_engine import LocalizationEngine
from navigation.engine.navigation_engine import NavigationEngine

from vision.camera import Camera
from vision.apriltag_detector import AprilTagDetector


class NavigationController:

    def __init__(
        self,
        campus: str,
        building: str,
        maps_root: str | Path = "navigation/maps",
    ):

        self.campus = campus
        self.building = building

        self.maps_root = Path(maps_root)

        # --------------------------------------------------
        # Load graph
        # --------------------------------------------------

        loader = GraphLoader(self.maps_root)

        self.graph = loader.load_building(
            campus=campus,
            building=building,
        )

        planner = DijkstraPlanner()

        apriltag_file = (
            self.maps_root
            / campus
            / building
            / "apriltags.json"
        )

        localization = LocalizationEngine(
            apriltag_file=apriltag_file,
            graph=self.graph,
        )

        self.navigation = NavigationEngine(
            graph=self.graph,
            planner=planner,
            localization=localization,
        )

        self.resolver = DestinationResolver(self.graph)

        self.camera = Camera()

        self.detector = AprilTagDetector()

        self.destination = None

        self.localized = False

    # --------------------------------------------------

    def ask_destination(self):
        """
        Ask until the typed place resolves to exactly one graph node.

        (Previously the raw text was handed to the planner as a node id,
        so "lab 1" failed unless the user typed the internal id "lab1".)
        """

        while True:

            text = input("\nDestination: ").strip()

            result = self.resolver.resolve(text)

            if result.status == "resolved":
                self.destination = result.node_id
                print(f"Going to {self.graph.nodes[self.destination].name}")
                return

            if result.status == "ambiguous":
                print("Which one?")
                for i, c in enumerate(result.candidates, 1):
                    print(f"  {i}. {c.name} (floor {c.floor})")
                pick = input("Number: ").strip()
                if pick.isdigit() and 1 <= int(pick) <= len(result.candidates):
                    self.destination = result.candidates[int(pick) - 1].node_id
                    return
                print("Not a valid choice.")
                continue

            hint = ", ".join(c.name for c in result.suggestions)
            print(f"Unknown place '{text}'." + (f" Did you mean: {hint}?" if hint else ""))

    # --------------------------------------------------

    def wait_for_localization(self):

        print("\nSearching for AprilTags...")

        current_pose = None

        while current_pose is None:

            frame = self.camera.read()

            detections = self.detector.detect(frame)

            self.detector.draw(frame, detections)

            self.camera.show(frame)

            ids = self.detector.tag_ids(
                detections
            )

            current_pose = (
                self.navigation._localization.localize(
                    ids
                )
            )

            if current_pose is not None:

                self.localized = True

                print("\nLocalized!")

                print(
                    f"Current Node : {current_pose.node.id}"
                )

                print(
                    f"Current Floor: {current_pose.floor}"
                )

                return current_pose

            if self.camera.key_pressed() == ord("q"):

                return None

    # --------------------------------------------------

    def start_navigation(
        self,
        current_pose,
    ):

        route = self.navigation.start_navigation(
            start=current_pose.node.id,
            destination=self.destination,
        )

        print("\nNavigation Started\n")

        print("Route:")

        for node in route.nodes:

            print(
                f"  {node.id} (Floor {node.floor})"
            )

    # --------------------------------------------------

    def run(self):

        print("=" * 60)
        print(" Indoor Navigation System ")
        print("=" * 60)

        self.ask_destination()

        with self.camera:

            pose = self.wait_for_localization()

            if pose is None:

                print("\nLocalization failed.")

                return

            self.start_navigation(pose)

            print("\nController initialized.")

            print(
                "\n(Main navigation loop will be added in Version 2)"
            )

            while True:

                if self.camera.key_pressed() == ord("q"):

                    break

        self.navigation.stop_navigation()