"""
Standalone perception server with a browser page.

    python perception_server.py                 # real models (what check_models.py verified)
    python perception_server.py --cpu           # force CPU
    python perception_server.py --fake          # FAKE detections: develop the UI without models
    python perception_server.py --https         # camera needs https unless you use localhost

Open http://localhost:5001  ->  turn the camera on, or upload a photo.

API (this is the contract the navigation frontend consumes)
    POST /frame            multipart "frame" (JPEG/PNG) or raw body  ->  PerceptionOutput JSON
    POST /api/read_text    same input (or none: re-uses the last frame)  ->  {"items": [...]}
    GET  /api/health       component status, device, fake flag
No authentication: use a trusted network or an SSH tunnel.
"""
import argparse
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "frontend_perception"


def decode(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    return None if img is None or img.size == 0 else img


def create_app(pipeline) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
    state = {"frame": None, "n": 0}
    lock = threading.Lock()

    def err(code, msg, status=400):
        return jsonify({"ok": False, "error": code, "message": msg}), status

    def get_image():
        f = request.files.get("frame")
        data = f.read() if f is not None else request.get_data()
        return decode(data) if data else None

    @app.get("/")
    def index():
        return send_from_directory(PAGE, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "fake": bool(getattr(pipeline, "fake", False)),
                        "available": pipeline.available, "capabilities": pipeline.capabilities()})

    @app.post("/frame")
    def frame():
        img = get_image()
        if img is None:
            return err("invalid_frame", "No decodable image was sent (multipart field 'frame' or raw body).")
        out = pipeline.analyze(img)
        with lock:
            state["frame"] = img
            state["n"] += 1
            n = state["n"]
        d = out.to_dict()
        d.update({"ok": True, "frame_id": n, "fake": bool(getattr(pipeline, "fake", False))})
        return jsonify(d)

    @app.post("/api/read_text")
    def read_text():
        img = get_image()
        with lock:
            if img is None:
                img = state["frame"]
        if img is None:
            return err("no_frame", "Send an image, or analyse a frame first.")
        try:
            items = pipeline.read_text(img)
        except Exception as exc:                                   # noqa: BLE001
            return err("ocr_unavailable", str(exc), 503)
        return jsonify({"ok": True, "items": [i.to_dict() for i in items],
                        "text": " | ".join(i.text for i in items)})

    @app.errorhandler(413)
    def too_big(_):
        return err("too_large", "Image too large.", 413)

    @app.errorhandler(Exception)
    def unexpected(exc):
        import traceback
        traceback.print_exc()
        return err("server_error", f"{type(exc).__name__}: {exc}", 500)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--faces", action="store_true")
    ap.add_argument("--https", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        os.environ["PERCEPTION_DEVICE"] = "cpu"

    if a.fake:
        from src.perception.fake import FakePipeline
        pipeline = FakePipeline()
        print("\n  *** FAKE MODE: detections are invented. Nothing real is running. ***")
    else:
        from src.perception.config import PerceptionConfig
        from src.perception.pipeline import PerceptionPipeline
        cfg = PerceptionConfig.from_env()
        cfg.use_faces = a.faces
        pipeline = PerceptionPipeline(cfg)
        threading.Thread(target=pipeline.warmup, daemon=True).start()
        for name, st in pipeline.capabilities().items():
            print(f"  {'ok ' if st['ok'] else 'OFF'} {name:18} {st['detail']}")

    scheme = "https" if a.https else "http"
    print(f"\n  open {scheme}://localhost:{a.port}/\n")
    create_app(pipeline).run(host=a.host, port=a.port, threaded=True, use_reloader=False,
                             ssl_context="adhoc" if a.https else None)


if __name__ == "__main__":
    main()
