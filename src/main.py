import cv2
import time
import threading
import os
import sys
import collections
import numpy as np

from flask import Flask, request, Response

from src.vision.yolo_detector import YOLODetector
from src.depth.midas_estimator import DepthEstimator
from src.fusion.distance_estimator import DistanceEstimator
from src.shared.enhancement.low_light import LowLightEnhancer

from src.vqa.clip_verifier import CLIPVerifier
from src.vqa.ocr_reader import OCRReader
from src.face.face_detector import FaceDetector
from src.face.face_recognizer import FaceRecognizer
import logging
logging.getLogger("werkzeug").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# NOTE ON THIS REWRITE
# ---------------------------------------------------------------------------
# The original file used cv2.VideoCapture(0, cv2.CAP_DSHOW) to grab frames
# from a LOCAL webcam, and cv2.imshow(...) to display results in a GUI window.
#
# On this DGX server:
#   - There is no physical webcam attached, so VideoCapture(0) can never work.
#   - The server is headless (no display), and the OpenCV build installed here
#     is opencv-contrib-python-headless (deliberately, to avoid a libGL crash),
#     which does not support cv2.imshow / cv2.waitKey at all.
#
# So this version instead:
#   1. Runs a small Flask server INSIDE this script that receives frames
#      posted from your laptop's webcam_client.py over the network.
#   2. Writes the latest processed/annotated frame to a .jpg file you can
#      view from JupyterLab (or via a browser, through the /output.jpg route)
#      instead of a GUI window.
#   3. Replaces the keyboard-driven 'v' / 'q' controls (which relied on an
#      active cv2 GUI window to capture keypresses) with simple terminal
#      stdin commands, since this script now runs as a plain background
#      process in a terminal.
#
# IMPORTANT: do NOT also run webcam_server.py separately anymore -- this file
# now runs its own Flask server on the same port (5000). Only run one at a
# time, or change PORT below if you want both running simultaneously.
# ---------------------------------------------------------------------------
#
# VOICE TRIGGER REWRITE (this version)
# ---------------------------------------------------------------------------
# Previously, pressing 'v' sliced the last VOICE_RECORD_SECONDS out of the
# rolling audio_buffer -- which meant it processed whatever was ALREADY
# sitting in the buffer *before* you pressed 'v' (i.e. the past), not what
# you say *after* pressing it. That caused truncated/garbled transcripts.
#
# This version:
#   1. On 'v', grabs a small pre-roll (~300ms) from the rolling buffer so
#      the very first phoneme of speech isn't clipped.
#   2. Flips shared.voice_state to "LISTENING".
#   3. While LISTENING, every incoming /audio POST also appends into
#      shared.utterance_buffer (in addition to the normal rolling buffer).
#   4. After VOICE_RECORD_SECONDS (+ a short grace period for any
#      in-flight network delay), flips back to "IDLE" and reads out
#      whatever was collected as the fresh utterance.
#   5. Guards against an empty/near-empty capture (e.g. mic client not
#      actually streaming at that moment) instead of crashing on
#      audio.min()/audio.max() with a zero-size array.
#
# NEW IN THIS VERSION -- PAUSE VISION PIPELINE DURING VOICE CAPTURE
# ---------------------------------------------------------------------------
# Even after the fixes above, captured audio was still coming back
# truncated (e.g. ~3.8s instead of the expected ~5.3s). At the same time,
# the log showed a CUDA/NVML RuntimeError firing from the YOLO detection
# call inside processing_worker. This is a strong signal of GPU/CPU/GIL
# contention: the vision pipeline (YOLO + MiDaS + CLIP + OCR + face
# detection/recognition) is running continuously in its own thread, and
# under load it can delay the Flask thread handling incoming /audio POSTs
# for long enough that chunks arrive late -- after the fixed capture
# window has already closed and been read out.
#
# The fix: pause the heavy per-frame vision processing while a voice query
# is actively being captured (shared.voice_state == "LISTENING"). Frame
# receiving (/frame) and the video feed keep working as before -- we just
# skip running YOLO/MiDaS/CLIP/OCR/face recognition on those frames for
# the ~5 seconds it takes to capture a voice query, freeing up the GPU/CPU
# so audio chunks are received and appended promptly.
# ---------------------------------------------------------------------------

FRAME_SERVER_HOST = "0.0.0.0"
FRAME_SERVER_PORT = 5000
OUTPUT_DIR = "/workspace/visual_assistive-system/captured_frames"
OUTPUT_FRAME_PATH = os.path.join(OUTPUT_DIR, "latest_output.jpg")

# Audio streaming settings. The DGX has no physical microphone, so audio
# captured on the laptop (via mic_client.py) is streamed here in small
# chunks and kept in a rolling buffer. When a voice query is triggered,
# fresh audio is captured live (see VOICE TRIGGER REWRITE note above)
# and fed into DualLanguageVoiceManager, exactly like a live recording.
AUDIO_SAMPLE_RATE = 16000
AUDIO_BUFFER_SECONDS = 15
VOICE_RECORD_SECONDS = 5
VOICE_PRE_ROLL_SECONDS = 0.3
VOICE_GRACE_SECONDS = 0.5  # extra wait after VOICE_RECORD_SECONDS, to let
                           # any delayed /audio chunks land before reading
                           # out the utterance buffer
MIN_VALID_SAMPLES = int(0.3 * AUDIO_SAMPLE_RATE)  # below this, treat the
                                                   # capture as empty/failed
                                                   # rather than feeding a
                                                   # near-empty array in


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_id = 0

        self.latest_display_frame = None
        self.latest_detections = []
        self.latest_faces = []
        self.latest_scene_text = ""
        self.latest_voice_result = None
        self.latest_voice_text = ""
        self.latest_voice_parsed = {}
        self.low_light = False
        self.status = "starting"
        self.running = True

        # Rolling buffer of int16 audio samples streamed from the laptop mic
        self.audio_buffer = collections.deque(
            maxlen=AUDIO_SAMPLE_RATE * AUDIO_BUFFER_SECONDS
        )

        # Voice trigger state -- replaces "grab last N seconds from the
        # rolling buffer" with "start collecting fresh audio the moment
        # v is pressed".
        self.voice_state = "IDLE"          # IDLE | LISTENING
        self.utterance_buffer = []
        self.voice_pre_roll_samples = int(VOICE_PRE_ROLL_SECONDS * AUDIO_SAMPLE_RATE)


def create_frame_server(shared: SharedState) -> Flask:
    """
    Flask app that receives frames posted by webcam_client.py (running on
    the laptop) and stores them into the shared state, replacing the old
    local cv2.VideoCapture read loop.
    """
    app = Flask(__name__)

    @app.route("/frame", methods=["POST"])
    def receive_frame():
        file = request.files.get("frame")
        if file is None:
            return {"status": "error", "message": "no 'frame' field in request"}, 400

        npimg = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if frame is None:
            return {"status": "error", "message": "could not decode frame"}, 400

        with shared.lock:
            shared.latest_frame = frame
            shared.latest_frame_id += 1
            frame_id = shared.latest_frame_id

        return {"status": "ok", "frame_count": frame_id, "shape": list(frame.shape)}

    @app.route("/audio", methods=["POST"])
    def receive_audio():
        """
        Receives raw int16 PCM mono audio chunks (16kHz) posted by
        mic_client.py running on the laptop, and appends them to a rolling
        buffer. This replaces sd.rec() which cannot work on this headless
        server (no microphone hardware attached).

        While a voice query is active (shared.voice_state == "LISTENING"),
        each incoming chunk is ALSO appended to shared.utterance_buffer,
        which is what actually gets transcribed -- this is what makes
        capture "fresh" instead of a slice of old buffered audio.
        """
        raw = request.get_data()
        if not raw:
            return {"status": "error", "message": "empty audio payload"}, 400

        samples = np.frombuffer(raw, dtype=np.int16)

        with shared.lock:
            shared.audio_buffer.extend(samples.tolist())
            buffer_len = len(shared.audio_buffer)

            if shared.voice_state == "LISTENING":
                shared.utterance_buffer.extend(samples.tolist())
                print(f"[AUDIO ARRIVAL] t={time.time():.3f} samples={len(samples)} "
                      f"utterance_total={len(shared.utterance_buffer)}")

        return {
            "status": "ok",
            "samples_received": int(len(samples)),
            "buffer_seconds": round(buffer_len / AUDIO_SAMPLE_RATE, 2),
        }

    @app.route("/output.jpg", methods=["GET"])
    def get_output():
        """
        Lets you view the latest annotated (processed) frame from a browser,
        e.g. http://172.16.224.125:5000/output.jpg -- since there is no
        cv2.imshow window on this headless server.
        """
        with shared.lock:
            display = shared.latest_display_frame

        if display is None:
            return Response(status=204)

        ok, buf = cv2.imencode(".jpg", display)
        if not ok:
            return Response(status=500)

        return Response(buf.tobytes(), mimetype="image/jpeg")

    @app.route("/status", methods=["GET"])
    def get_status():
        with shared.lock:
            return {
                "status": shared.status,
                "frame_id": shared.latest_frame_id,
                "num_detections": len(shared.latest_detections),
                "num_faces": len(shared.latest_faces),
                "low_light": shared.low_light,
                "voice_state": shared.voice_state,
            }

    @app.route("/video_feed", methods=["GET"])
    def video_feed():
        """
        Live MJPEG stream of the annotated output. Open this URL directly in
        a browser (e.g. http://172.16.224.125:5000/video_feed) to see a
        continuously updating video, instead of manually refreshing a static
        .jpg. This works natively in browsers via the
        multipart/x-mixed-replace content type -- no extra JS/player needed.
        """
        def generate():
            while True:
                with shared.lock:
                    display = shared.latest_display_frame

                if display is None:
                    time.sleep(0.05)
                    continue

                ok, buf = cv2.imencode(".jpg", display)
                if not ok:
                    time.sleep(0.05)
                    continue

                frame_bytes = buf.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.03)  # ~30 fps cap

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def start_frame_server(shared: SharedState):
    app = create_frame_server(shared)
    thread = threading.Thread(
        target=lambda: app.run(
            host=FRAME_SERVER_HOST,
            port=FRAME_SERVER_PORT,
            threaded=True,
            use_reloader=False,
        ),
        daemon=True,
    )
    thread.start()
    return thread


def draw_overlay(frame, detections, faces, scene_text, low_light, voice_text=""):
    display = frame.copy()
    y = 25

    lines = []

    if detections:
        obj_lines = []
        for det in detections[:3]:
            obj_lines.append(f"{det['object']} ({det.get('distance', 'N/A')})")
        lines.append("Objects: " + ", ".join(obj_lines))

    if faces:
        face_lines = []
        for face in faces[:3]:
            face_lines.append(f"{face.get('name', 'Unknown')} ({face.get('position', 'center')})")
        lines.append("Faces: " + ", ".join(face_lines))

    if scene_text:
        lines.append("Text: " + scene_text[:80])

    if voice_text:
        lines.append("Voice: " + voice_text[:80])

    lines.append(f"Low light: {low_light}")

    for line in lines:
        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 25

    return display


def summarize_scene(detections, faces, scene_text):
    parts = []

    if detections:
        obj_desc = []
        for det in detections[:3]:
            obj_desc.append(f"{det['object']} {det.get('position', '')} {det.get('distance', '')}".strip())
        parts.append("Objects: " + ", ".join(obj_desc))

    if faces:
        face_desc = []
        for face in faces[:3]:
            face_desc.append(f"{face.get('name', 'Unknown')} on {face.get('position', 'center')}")
        parts.append("Faces: " + ", ".join(face_desc))

    if scene_text:
        parts.append("Text: " + scene_text)

    return " | ".join(parts) if parts else "No clear scene information available."


def resolve_voice_query(parsed, detections, faces, scene_text):
    intent = parsed.get("intent", "unknown")
    target = str(parsed.get("target_object", "unknown")).lower()
    needs_clarification = parsed.get("needs_clarification", False)

    if needs_clarification:
        return "I am not fully sure. Please repeat the question more clearly."

    if intent == "text_read":
        return scene_text if scene_text else "No readable text found."

    if intent == "face_query":
        if not faces:
            return "No faces detected."
        names = []
        for face in faces[:3]:
            name = face.get("name", "Unknown")
            pos = face.get("position", "center")
            names.append(f"{name} on the {pos}")
        return "I can see " + ", ".join(names) + "."

    if intent == "scene_description":
        return summarize_scene(detections, faces, scene_text)

    if intent == "object_presence":
        if target == "unknown":
            return "I could not identify the object clearly."
        for det in detections:
            obj = det.get("object", "").lower()
            if target in obj or obj in target:
                pos = det.get("position", "center")
                dist = det.get("distance", "unknown")
                return f"Yes, I can see a {det['object']} on the {pos}, {dist}."
        return f"I cannot find a {target} in the current scene."

    if intent == "distance_query":
        if target != "unknown":
            for det in detections:
                obj = det.get("object", "").lower()
                if target in obj or obj in target:
                    return f"The {det['object']} is {det.get('distance', 'unknown')} away."
            return f"I cannot find a {target} to measure distance."
        if detections:
            det = detections[0]
            return f"The nearest object seems to be {det['object']} and it is {det.get('distance', 'unknown')} away."
        return "No object detected for distance estimation."

    return "I could not understand the voice query clearly."


def processing_worker(shared, detector, depth_estimator, distance_estimator, enhancer,
                       clip_verifier, ocr_reader, face_detector, face_recognizer):
    last_processed_id = -1

    while shared.running:
        # --- Pause heavy vision inference while a voice query is being
        # captured, to avoid GPU/CPU/GIL contention delaying incoming
        # /audio chunks (this was causing truncated voice captures). The
        # /frame endpoint keeps accepting frames normally either way --
        # we just skip running the expensive pipeline on them for this
        # short window, and briefly sleep so this loop doesn't spin.
        with shared.lock:
            currently_listening = (shared.voice_state == "LISTENING")

        if currently_listening:
            time.sleep(0.05)
            continue

        with shared.lock:
            if shared.latest_frame is None or shared.latest_frame_id == last_processed_id:
                frame = None
            else:
                frame = shared.latest_frame.copy()
                current_id = shared.latest_frame_id

        if frame is None:
            time.sleep(0.01)
            continue

        try:
            processed_frame, enhanced_flag = enhancer.process(frame)
            infer_frame = cv2.resize(processed_frame, (416, 416))

            detections, _ = detector.detect(infer_frame, draw=False)

            depth_map = depth_estimator.estimate(infer_frame)
            for det in detections:
                bbox = det["bbox"]
                det["distance"] = distance_estimator.estimate(depth_map, bbox)

            verified_detections = []
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                crop = infer_frame[y1:y2, x1:x2]

                if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                    continue

                clip_score = clip_verifier.verify_crop(crop, det["object"])
                det["clip_score"] = clip_score

                if clip_score > 0.25:
                    verified_detections.append(det)

            try:
                scene_text = ocr_reader.extract_text(
                    processed_frame, verified_detections, detection_frame_shape=infer_frame.shape[:2]
                )
            except Exception:
                import traceback
                print("[OCR ERROR] extract_text raised an exception -- skipping OCR this frame:")
                traceback.print_exc()
                scene_text = shared.latest_scene_text  # keep last known-good value

            faces = face_detector.detect(infer_frame)
            for face in faces:
                try:
                    name, recog_conf = face_recognizer.recognize(infer_frame, face["bbox"])
                except Exception:
                    name, recog_conf = "Unknown", 0.0
                face["name"] = name
                face["recognition_confidence"] = round(recog_conf, 2)

            voice_text = ""
            with shared.lock:
                if shared.latest_voice_result:
                    voice_text = shared.latest_voice_text

            display = draw_overlay(
                infer_frame,
                verified_detections,
                faces,
                scene_text,
                enhanced_flag,
                voice_text=voice_text,
            )

            for face in faces:
                x1, y1, x2, y2 = face["bbox"]
                name = face.get("name", "Unknown")
                recog_conf = face.get("recognition_confidence", 0.0)

                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    display,
                    f"{name} ({recog_conf})",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                )

            with shared.lock:
                shared.latest_display_frame = display
                shared.latest_detections = verified_detections
                shared.latest_faces = faces
                shared.latest_scene_text = scene_text
                shared.low_light = enhanced_flag
                shared.status = f"processed frame {current_id}"

            # Save the annotated frame to disk so it can be viewed from
            # JupyterLab (cv2.imread) without needing a GUI window.
            try:
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                cv2.imwrite(OUTPUT_FRAME_PATH, display)
            except Exception:
                pass

        except Exception:
            # Catch-all so ANY unexpected error in per-frame processing
            # (OCR, YOLO, depth, face recognition, etc.) is printed and
            # skipped, instead of silently killing this background thread
            # and freezing the entire pipeline with no further updates.
            import traceback
            print(f"[PROCESSING ERROR] frame {current_id} failed, skipping:")
            traceback.print_exc()

        last_processed_id = current_id


def stdin_command_listener(shared, voice_manager_holder):
    """
    Replaces the old cv2.waitKey() keyboard shortcuts ('v' to listen,
    'q' to quit), which required an active GUI window to capture keypresses.
    This reads commands typed directly into the terminal instead, since this
    script runs headless.

    Type 'v' + Enter to trigger voice listening.
    Type 'q' + Enter to quit.
    """
    print("Type 'v' + Enter to trigger voice query, 'q' + Enter to quit.")
    for line in sys.stdin:
        cmd = line.strip().lower()

        if cmd == "q":
            shared.running = False
            break

        if cmd == "v":
            try:
                # --- Fresh capture instead of a slice of the old buffer ---
                # Setting voice_state = "LISTENING" here also pauses the
                # vision pipeline in processing_worker for the duration of
                # capture, so /audio chunks aren't delayed by GPU/CPU load.
                with shared.lock:
                    pre_roll = list(shared.audio_buffer)[-shared.voice_pre_roll_samples:]
                    shared.utterance_buffer = list(pre_roll)
                    shared.voice_state = "LISTENING"

                print("[VOICE] Speak now...")
                time.sleep(VOICE_RECORD_SECONDS)
                time.sleep(VOICE_GRACE_SECONDS)  # let any delayed /audio chunks land

                with shared.lock:
                    shared.voice_state = "IDLE"
                    captured = shared.utterance_buffer
                    shared.utterance_buffer = []

                # Guard against an empty/near-empty capture -- e.g. the mic
                # client wasn't actually connected/streaming at that moment.
                # Feeding an empty array into np.min()/np.max() downstream
                # crashes with "zero-size array to reduction operation".
                if len(captured) < MIN_VALID_SAMPLES:
                    have_secs = round(len(captured) / AUDIO_SAMPLE_RATE, 2)
                    print(
                        f"[VOICE] Captured audio too short/empty "
                        f"({have_secs}s). Check that mic_client.py is "
                        f"running and actively streaming, then try again."
                    )
                    continue

                audio_array = np.array(captured, dtype=np.int16)
                got_secs = round(len(captured) / AUDIO_SAMPLE_RATE, 2)
                print(f"[VOICE] Captured {got_secs}s of audio "
                      f"({len(captured)} samples).")

                if voice_manager_holder["instance"] is None:
                    from src.voice.voice_manager import DualLanguageVoiceManager
                    voice_manager_holder["instance"] = DualLanguageVoiceManager(
                        hindi_model_path="models/vosk-model-hi-0.22",
                        english_model_path="models/vosk-model-en-us-0.22",
                        record_seconds=VOICE_RECORD_SECONDS,
                    )

                voice_manager = voice_manager_holder["instance"]
                print("[VOICE] Transcribing captured audio...")
                result = voice_manager.listen_and_parse(audio=audio_array)
                parsed = result["parsed"] if "parsed" in result else result["intent"]

                with shared.lock:
                    detections = shared.latest_detections
                    faces = shared.latest_faces
                    scene_text = shared.latest_scene_text

                response = resolve_voice_query(parsed, detections, faces, scene_text)

                with shared.lock:
                    shared.latest_voice_result = result
                    shared.latest_voice_text = result["raw_text"]
                    shared.latest_voice_parsed = parsed
                    shared.status = response

                print("\n[VOICE RAW]:", result["raw_text"])
                print("[VOICE LANG]:", result["language"])
                print("[VOICE PARSED]:", parsed)
                print("[VOICE RESPONSE]:", response)

            except Exception:
                # A missing package, missing model file, or any other error
                # in the voice path must NOT be allowed to crash the whole
                # process -- this runs in the main thread, so an uncaught
                # exception here previously took down video/OCR/face
                # processing too, forcing a full restart just to fix voice.
                import traceback
                print("[VOICE ERROR] voice command failed, but the rest of "
                      "the pipeline keeps running:")
                traceback.print_exc()
                # Reset the manager instance in case it was left half-built
                # (e.g. model loading failed partway through construction).
                voice_manager_holder["instance"] = None
                # Also reset voice state in case the exception happened
                # before the IDLE reset above ran, so the next 'v' press
                # starts clean instead of thinking a listen is still active,
                # and so the vision pipeline resumes.
                with shared.lock:
                    shared.voice_state = "IDLE"
                    shared.utterance_buffer = []


def main():
    detector = YOLODetector()
    depth_estimator = DepthEstimator()
    distance_estimator = DistanceEstimator()
    enhancer = LowLightEnhancer()
    face_detector = FaceDetector()
    face_recognizer = FaceRecognizer()
    clip_verifier = CLIPVerifier()
    ocr_reader = OCRReader()

    shared = SharedState()
    voice_manager_holder = {"instance": None}

    print(f"Starting frame receiver on http://{FRAME_SERVER_HOST}:{FRAME_SERVER_PORT}/frame")
    print("Run webcam_client.py on your laptop pointing at this server's IP.")
    print(f"View live output at http://<server-ip>:{FRAME_SERVER_PORT}/video_feed")
    print("Run mic_client.py on your laptop to stream microphone audio for voice queries.")
    start_frame_server(shared)

    worker = threading.Thread(
        target=processing_worker,
        args=(
            shared,
            detector,
            depth_estimator,
            distance_estimator,
            enhancer,
            clip_verifier,
            ocr_reader,
            face_detector,
            face_recognizer,
        ),
        daemon=True,
    )
    worker.start()

    shared.status = "waiting for frames from laptop..."

    try:
        # Blocks here reading terminal commands ('v' / 'q') until quit.
        stdin_command_listener(shared, voice_manager_holder)
    finally:
        shared.running = False


if __name__ == "__main__":
    main()