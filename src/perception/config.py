"""
Settings of the perception pipeline.  Every value can be overridden with a
``PERCEPTION_*`` environment variable, e.g. ``PERCEPTION_DEVICE=cpu``.

The defaults are chosen for a CPU-only laptop; on a GPU the same code runs with
depth and OCR every frame (``PERCEPTION_DEPTH_EVERY=1``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.perception.paths import ROOT, env


# Real-world heights (metres) used for the size-prior distance estimate.  These are
# averages, so the estimate is rough (expect +-30%).  Only classes with a fairly
# constant height are listed.
KNOWN_HEIGHT_M = {
    "person": 1.70, "chair": 0.90, "couch": 0.85, "bench": 0.85, "dining table": 0.75,
    "refrigerator": 1.80, "bicycle": 1.00, "potted plant": 0.60, "suitcase": 0.60,
    "tv": 0.50, "toilet": 0.40, "bed": 0.55,
}

# Classes that matter as obstacles for a walking user.  Everything else the detector
# finds (cup, book, remote, ...) is still reported but never triggers a warning.
OBSTACLE_CLASSES = {
    "person", "chair", "couch", "bench", "dining table", "bed", "refrigerator", "bicycle",
    "potted plant", "suitcase", "backpack", "handbag", "tv", "toilet", "motorcycle", "car",
    "truck", "bus", "dog", "cat", "fire hydrant", "stop sign", "umbrella", "sink",
}


@dataclass
class PerceptionConfig:
    # ---- general --------------------------------------------------------
    device: str = "auto"   
                  # auto | cpu | cuda
    cpu_threads: int = 0                 # 0 = auto: half of the cores, so the PC stays usable
    profile: str = "auto"                # auto | light | full (auto = light on CPU)
    work_max_side: int = 640             # frames are shrunk (aspect kept) to this longest side

    # ---- object detection -----------------------------------------------
    yolo_weights: str = "yolov8n.pt"
    yolo_conf: float = 0.40
    yolo_imgsz: int = 416
    enabled_classes: list[str] | None = None      # None = all COCO classes

    # ---- depth + distance -----------------------------------------------
    use_depth: bool = True
    depth_every: int = 2                 # run MiDaS every N frames (1 on GPU)
    near_depth: float = 0.75             # normalised nearness above this = "very close"
    mid_depth: float = 0.45
    very_close_m: float = 1.0            # size-prior thresholds
    close_m: float = 2.5
    vfov_deg: float = 60.0               # vertical field of view of the camera (calibrate!)
    calibration_file: str = str(ROOT / "calibration.json")

    # ---- text -----------------------------------------------------------
    use_ocr: bool = True
    ocr_regions: bool = True             # continuous OCR inside text-bearing detections
    ocr_every: int = 3
    ocr_languages: list[str] = field(default_factory=lambda: ["en"])

    # ---- faces ----------------------------------------------------------
    use_faces: bool = False              # off by default: privacy + needs enrolled faces
    known_faces_dir: str = str(ROOT / "src" / "face" / "known_faces")
    face_every: int = 2

    # ---- optional ---------------------------------------------------------
    use_clip: bool = False               # off: slow, and little gain for YOLOv8n output
    low_light_threshold: float = 70.0
    blur_threshold: float = 35.0

    @classmethod
    def from_env(cls) -> "PerceptionConfig":
        c = cls()
        c.device = env("DEVICE", c.device)
        c.cpu_threads = env("CPU_THREADS", c.cpu_threads, int)
        c.profile = env("PROFILE", c.profile)
        c.work_max_side = env("WORK_MAX_SIDE", c.work_max_side, int)
        c.yolo_weights = env("YOLO_WEIGHTS", c.yolo_weights)
        c.yolo_conf = env("YOLO_CONF", c.yolo_conf, float)
        c.yolo_imgsz = env("YOLO_IMGSZ", c.yolo_imgsz, int)
        c.use_depth = env("USE_DEPTH", c.use_depth, bool)
        c.depth_every = env("DEPTH_EVERY", c.depth_every, int)
        c.vfov_deg = env("VFOV_DEG", c.vfov_deg, float)
        c.use_ocr = env("USE_OCR", c.use_ocr, bool)
        c.ocr_every = env("OCR_EVERY", c.ocr_every, int)
        c.use_faces = env("USE_FACES", c.use_faces, bool)
        c.use_clip = env("USE_CLIP", c.use_clip, bool)
        c.known_faces_dir = env("KNOWN_FACES_DIR", c.known_faces_dir)
        return c
