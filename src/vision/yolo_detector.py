"""YOLOv8 object detector (COCO-80).

NOTE: COCO has no door, stairs, wall or sign classes, so this model cannot detect them.
It is used for obstacles (person, chair, table, ...).
"""
import os

from src.perception.paths import find_file


def resolve_weights(weights: str = "yolov8n.pt") -> str:
    """Absolute path of the weights if they exist locally, else the bare name.

    A bare name makes ultralytics try to DOWNLOAD the file (needs internet), so we warn.
    """
    found = find_file(weights)
    if found is not None:
        return str(found)
    print(f"[WARN] {weights} not found next to the project; ultralytics will try to download it "
          f"(internet needed). Put the file in the project root to avoid this.")
    return weights


class YOLODetector:

    def __init__(self, weights="yolov8n.pt", device=None, conf=0.4, imgsz=416, classes=None):
        import torch
        from ultralytics import YOLO

        self.device = device if device and device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] YOLO using device: {self.device}")
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(resolve_weights(weights))
        self.names = self.model.names

        self.class_ids = None
        if classes:
            wanted = {c.lower() for c in classes}
            self.class_ids = [i for i, n in self.names.items() if n.lower() in wanted]

    def get_position(self, bbox, frame_width):
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2
        if center_x < frame_width / 3:
            return "left"
        elif center_x < 2 * frame_width / 3:
            return "center"
        return "right"

    def detect(self, frame, draw=False):
        """Returns (detections, annotated_frame).  Boxes are in pixels of ``frame``."""
        results = self.model(frame, device=self.device, conf=self.conf, imgsz=self.imgsz,
                             classes=self.class_ids, verbose=False)

        detections = []
        h, w = frame.shape[:2]

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = [max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))]
                detections.append({
                    "object": self.names[cls],
                    "bbox": bbox,
                    "confidence": round(conf, 2),
                    "position": self.get_position(bbox, w),
                })

        annotated = results[0].plot() if (draw and len(results)) else frame
        return detections, annotated
