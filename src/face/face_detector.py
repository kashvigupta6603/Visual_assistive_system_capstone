import os

import cv2

from src.perception.paths import find_file


class FaceDetector:
    """Face detection.

    Uses OpenCV's YuNet (accurate, small, CPU friendly) when its ONNX file is available:
        models/face_detection_yunet_2023mar.onnx
        (https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
    and falls back to the Haar cascade that ships with OpenCV (works everywhere, but misses
    side faces and gives more false positives).
    """

    YUNET = "face_detection_yunet_2023mar.onnx"

    def __init__(self, score_threshold=0.7):
        self.backend = "haar"
        self._yunet = None
        yunet_path = find_file(self.YUNET)
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN_create"):
            try:
                self._yunet = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320), score_threshold, 0.3, 50)
                self.backend = "yunet"
            except Exception as exc:                       # noqa: BLE001
                print(f"[WARN] YuNet failed to load ({exc}); using Haar cascade")

        if self._yunet is None:
            path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if not os.path.exists(path):
                path = "/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "No face model: this OpenCV build has no Haar cascades. Either put "
                    f"{self.YUNET} in ./models (opencv_zoo) or use: pip install \"opencv-contrib-python>=4.8,<5\"")
            self.face_cascade = cv2.CascadeClassifier(path)
            if self.face_cascade.empty():
                raise RuntimeError("Could not load Haar cascade face detector")
        print(f"[INFO] Face detector backend: {self.backend}")

    def get_position(self, bbox, frame_width):
        x, y, w, h = bbox
        center_x = x + w / 2
        if center_x < frame_width / 3:
            return "left"
        elif center_x < 2 * frame_width / 3:
            return "center"
        return "right"

    def detect(self, frame):
        h_img, w_img = frame.shape[:2]
        boxes = []                                          # (x, y, w, h, score)

        if self._yunet is not None:
            self._yunet.setInputSize((w_img, h_img))
            _, faces = self._yunet.detect(frame)
            for f in (faces if faces is not None else []):
                boxes.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1])))
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)):
                boxes.append((int(x), int(y), int(w), int(h), 1.0))

        detections = []
        for x, y, w, h, score in boxes:
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w_img, x + w), min(h_img, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append({"bbox": [x1, y1, x2, y2], "position": self.get_position((x, y, w, h), w_img),
                               "confidence": round(score, 2)})
        return detections

    def draw(self, frame, detections):
        annotated = frame.copy()
        for face in detections:
            x1, y1, x2, y2 = face["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(annotated, f"Face: {face['position']}", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        return annotated
