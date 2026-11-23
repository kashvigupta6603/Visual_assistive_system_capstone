from ultralytics import YOLO
import torch

class YOLODetector:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Using device: {self.device}")
        self.model = YOLO("yolov8n.pt")
        self.model.to(self.device)

    def get_position(self, bbox, frame_width):
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2

        if center_x < frame_width / 3:
            return "left"
        elif center_x < 2 * frame_width / 3:
            return "center"
        else:
            return "right"

    def detect(self, frame, draw=False):
        results = self.model(frame, device=self.device, conf=0.4, imgsz=416, verbose=False)

        detections = []
        h, w, _ = frame.shape

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                label = self.model.names[cls]
                bbox = [int(x1), int(y1), int(x2), int(y2)]
                position = self.get_position(bbox, w)

                detections.append({
                    "object": label,
                    "bbox": bbox,
                    "confidence": round(conf, 2),
                    "position": position
                })

        annotated = frame.copy()
        if draw:
            annotated = results[0].plot()

        return detections, annotated