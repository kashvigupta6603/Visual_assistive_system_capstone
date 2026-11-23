"""
camera.py

Simple webcam wrapper used by the vision subsystem.

Responsibilities:
- Open the laptop webcam
- Read frames
- Release the camera safely

This module does NOT know anything about:
- AprilTags
- Navigation
- Localization
"""

from __future__ import annotations

import cv2


class Camera:
    """
    Wrapper around OpenCV VideoCapture.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
    ):

        self.camera_index = camera_index

        self.width = width
        self.height = height

        self._capture = None

    def open(self) -> None:
        """
        Open the webcam.
        """

        if self._capture is not None:
            return

        self._capture = cv2.VideoCapture(self.camera_index)

        if not self._capture.isOpened():
            raise RuntimeError(
                f"Unable to open camera {self.camera_index}"
            )

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        """
        Read one frame.

        Returns
        -------
        frame : numpy.ndarray
        """

        if self._capture is None:
            raise RuntimeError(
                "Camera has not been opened."
            )

        success, frame = self._capture.read()

        if not success:
            raise RuntimeError(
                "Failed to read frame from camera."
            )

        return frame

    def show(
        self,
        frame,
        window_name: str = "Assistive Navigation",
    ) -> None:
        """
        Display a frame.
        """

        cv2.imshow(window_name, frame)

    @staticmethod
    def key_pressed(delay: int = 1) -> int:
        """
        Return pressed key.
        """

        return cv2.waitKey(delay) & 0xFF

    def release(self) -> None:
        """
        Release webcam.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None

        cv2.destroyAllWindows()

    def __enter__(self):

        self.open()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):

        self.release()