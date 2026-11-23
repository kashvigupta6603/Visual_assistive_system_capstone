"""Draw a PerceptionOutput on a frame (for debugging and demos)."""
import cv2

from src.perception.types import PerceptionOutput

_COL = {"very close": (60, 60, 255), "close": (0, 170, 255), "far": (80, 200, 80), "unknown": (200, 200, 200)}


def annotate(frame, out: PerceptionOutput):
    img = frame.copy()
    h, w = img.shape[:2]
    for d in out.detections:
        x1, y1, x2, y2 = int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w), int(d.box[3] * h)
        col = _COL.get(d.distance, _COL["unknown"])
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        m = f" ~{d.distance_m:.1f}m" if d.distance_m else ""
        cv2.putText(img, f"{d.label} {d.confidence:.2f} {d.distance}{m}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    for f in out.faces:
        x1, y1, x2, y2 = int(f.box[0] * w), int(f.box[1] * h), int(f.box[2] * w), int(f.box[3] * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.putText(img, f.name, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)
    if out.text:
        cv2.putText(img, f"text: {out.text[:60]}", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    if out.enhanced:
        cv2.putText(img, "LOW LIGHT: enhanced", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return img
