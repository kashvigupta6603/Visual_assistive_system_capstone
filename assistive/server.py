"""
server.py - Flask application: JSON API + the browser frontend.

Backwards compatible with Team 1's laptop clients:
    POST /frame        multipart field "frame" (JPEG)   [also raw image/jpeg]
    GET  /status       quick status
    GET  /output.jpg   latest annotated frame
    GET  /video_feed   MJPEG stream of annotated frames

New JSON API used by ``frontend/index.html``:
    GET  /api/state            full snapshot (localization, navigation, capabilities)
    GET  /api/map              floors, nodes, edges, tags
    GET  /api/destinations     catalogue for the picker
    GET  /api/events?since=N   speech/log events with seq > N
    POST /api/command          {"text": "take me to lab 3"}
    POST /api/voice            raw int16 mono 16 kHz PCM body
    POST /api/navigate         {"node_id": "lab3"}
    POST /api/stop | /api/repeat | /api/reset
    POST /api/simulate/tag     {"tag_id": 3}          (labelled simulated)

There is NO authentication.  Run it on a trusted network or behind an SSH
tunnel (see README).
"""

from __future__ import annotations

import argparse
from werkzeug.exceptions import HTTPException
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from assistive.config import ROOT, AssistiveConfig
from assistive.service import AssistiveSystem, FrameError
import hmac, os

FRONTEND = ROOT / "frontend"
MAX_VOICE_BYTES = 16000 * 2 * 20          # 20 seconds of audio


def create_app(system: AssistiveSystem | None = None) -> Flask:

    system = system or AssistiveSystem()
    app = Flask(__name__, static_folder=None)
    @app.before_request
    def _access_gate():
        token = os.environ.get("ASSISTIVE_TOKEN", "")
        if not token:
            return None
        sent = request.args.get("key", "") or request.cookies.get("access", "")
        if not hmac.compare_digest(sent.encode(), token.encode()):
            return Response("Access denied", status=401)
        return None

    @app.after_request
    def _access_cookie(resp):
        token = os.environ.get("ASSISTIVE_TOKEN", "")
        key = request.args.get("key", "")
        if token and key and hmac.compare_digest(key.encode(), token.encode()):
            resp.set_cookie("access", token, max_age=7 * 86400, httponly=True,
                            samesite="Lax",
                            secure=request.headers.get("X-Forwarded-Proto") == "https")
        return resp
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.config["system"] = system

    def err(code: str, message: str, status: int = 400):
        return jsonify({"ok": False, "error": code, "message": message}), status

    # ------------------------------------------------------------ frontend

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND, "index.html")

    @app.get("/frontend/<path:name>")
    def assets(name: str):
        return send_from_directory(FRONTEND, name)

    # -------------------------------------------------------------- frames

    @app.post("/frame")
    def frame():
        f = request.files.get("frame")
        data = f.read() if f is not None else request.get_data()
        if not data:
            return err("no_frame", "No image was sent (multipart field 'frame' or raw body).")
        try:
            return jsonify(system.process_frame(data))
        except FrameError as exc:
            return err("invalid_frame", str(exc))

    # ---------------------------------------------------------------- state

    @app.get("/api/state")
    def state():
        return jsonify(system.state())

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "mode": system.perception.name,
                        "capabilities": system.capabilities()})

    @app.get("/api/map")
    def map_():
        return jsonify(system.map_data())

    @app.get("/api/destinations")
    def destinations():
        return jsonify({"destinations": system.resolver.catalog()})

    @app.get("/api/events")
    def events():
        try:
            since = int(request.args.get("since", 0))
        except ValueError:
            since = 0
        system.tick()
        return jsonify({"events": system.events_since(since), "last_seq": system.last_seq})

    # ------------------------------------------------------------- commands

    @app.post("/api/command")
    def command():
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return err("empty", "Please type or say a command.")
        return jsonify(system.handle_command(text))

    @app.post("/api/voice")
    def voice():
        system.voice.set_language({"pa": "pa-IN", "hi": "hi-IN", "en": "en-IN"}.get(
            request.args.get("lang", ""), system.voice.language))        
        data = request.get_data()
        if not data:
            return err("empty_audio", "No audio received.")
        if len(data) > MAX_VOICE_BYTES:
            return err("audio_too_long", "Audio longer than 20 seconds.")
        out = system.handle_voice(data)
        return jsonify(out), (200 if out["ok"] or out["intent"] != "voice_unavailable" else 503)

    @app.post("/api/tts")
    def tts():
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()[:600]
        lang = str(body.get("lang", "en"))
        if not text:
            return err("empty_text", "No text to speak.")
        r = system.speech.speak(text, lang)
        if not r.get("ok"):
            return err(r.get("error", "tts_failed"), str(r.get("detail") or r.get("error")), 503)
        return Response(r["audio"], mimetype=r["mime"])
    
    @app.post("/api/navigate")
    def navigate():
        body = request.get_json(silent=True) or {}
        node_id = str(body.get("node_id", "")).strip()
        if not node_id:
            return err("empty", "node_id is required.")
        return jsonify(system.navigate_node(node_id))

    @app.post("/api/stop")
    def stop():
        return jsonify(system.handle_command("stop"))

    @app.post("/api/repeat")
    def repeat():
        return jsonify(system.handle_command("repeat"))

    @app.post("/api/reset")
    def reset():
        return jsonify(system.reset())

    @app.post("/api/simulate/tag")
    def simulate():
        body = request.get_json(silent=True) or {}
        try:
            tag_id = int(body.get("tag_id"))
        except (TypeError, ValueError):
            return err("bad_tag", "tag_id must be an integer.")
        out = system.simulate_tag(tag_id)
        return jsonify(out), (200 if out["ok"] else 400)

    # ------------------------------------------------- Team 1 compatibility

    @app.get("/status")
    def status():
        s = system.state()
        return jsonify({
            "status": "ok", "mode": s["mode"],
            "localization": s["localization"]["state"],
            "navigation": s["navigation"]["state"],
            "frame_id": system._frame_id,                    # noqa: SLF001
        })

    @app.get("/output.jpg")
    def output():
        jpg = system.annotated_jpeg()
        if jpg is None:
            return Response(status=204)
        return Response(jpg, mimetype="image/jpeg")

    @app.get("/video_feed")
    def video_feed():
        def gen():
            while True:
                jpg = system.annotated_jpeg()
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.1)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # --------------------------------------------------------------- errors

    @app.errorhandler(413)
    def too_big(_):
        return err("too_large", "Upload too large.", 413)

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):
            return err(
                (exc.name or "error").lower().replace(" ", "_"),
                exc.description or exc.name,
                exc.code or 500,
            )
        import traceback
        traceback.print_exc()
        return err("server_error", f"{type(exc).__name__}: {exc}", 500)

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Indoor navigation assistant server")
    cfg = AssistiveConfig.from_env()
    p.add_argument("--host", default=cfg.host)
    p.add_argument("--port", type=int, default=cfg.port)
    p.add_argument("--mode", choices=["auto", "full", "lite"], default=cfg.mode)
    p.add_argument("--https", action="store_true",
                   help="self-signed HTTPS (needed for camera/mic when not on localhost)")
    p.add_argument("--no-voice", action="store_true")
    args = p.parse_args()

    cfg.host, cfg.port, cfg.mode = args.host, args.port, args.mode
    if args.no_voice:
        cfg.voice_enabled = False

    system = AssistiveSystem(cfg)
    system.voice.start_loading(background=True)

    scheme = "https" if args.https else "http"
    print(f"\n  Perception : {system.perception.name}")
    print(f"  AprilTags  : {system.tags.backend}")
    print(f"  Voice      : {system.voice.state} (loads in background)")
    print(f"  Open       : {scheme}://localhost:{cfg.port}/\n")

    create_app(system).run(
        host=cfg.host, port=cfg.port, threaded=True, use_reloader=False,
        ssl_context="adhoc" if args.https else None,
    )


if __name__ == "__main__":
    main()
