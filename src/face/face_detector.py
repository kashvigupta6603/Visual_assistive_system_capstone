import cv2
import os


class FaceDetector:
    def __init__(self):
        # Absolute path to Haar Cascade
        # Prefer the cascade bundled with the installed OpenCV; fall back
        # to the DGX system path the original code hard-coded.
        HAAR = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        ) if hasattr(cv2, "data") else ""

        if not os.path.exists(HAAR):
            HAAR = "/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"

        if not os.path.exists(HAAR):
            raise FileNotFoundError(f"Haar cascade not found: {HAAR}")

        self.face_cascade = cv2.CascadeClassifier(HAAR)

        if self.face_cascade.empty():
            raise RuntimeError("Could not load Haar cascade face detector")

    def get_position(self, bbox, frame_width):
        x, y, w, h = bbox
        center_x = x + w / 2

        if center_x < frame_width / 3:
            return "left"
        elif center_x < 2 * frame_width / 3:
            return "center"
        else:
            return "right"

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        detections = []
        frame_height, frame_width = gray.shape[:2]

        for (x, y, w, h) in faces:
            bbox = [int(x), int(y), int(x + w), int(y + h)]
            position = self.get_position((x, y, w, h), frame_width)

            detections.append({
                "bbox": bbox,
                "position": position,
                "confidence": 1.0
            })

        return detections

    def draw(self, frame, detections):
        annotated = frame.copy()

        for face in detections:
            x1, y1, x2, y2 = face["bbox"]
            position = face["position"]

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

            cv2.putText(
                annotated,
                f"Face: {position}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

        return annotated