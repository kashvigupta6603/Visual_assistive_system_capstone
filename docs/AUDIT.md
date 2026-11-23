# Repository audit and feature status

Audited from the two uploaded zips (`In.zip` = navigation, `visual_assistive-system (2).zip` = perception).
Model weights (Vosk, Qwen, MiDaS, CLIP, EasyOCR, emotion2vec, BLIP) were **not** in the upload, so nothing that needs
them could be executed during this review. Everything marked *verified* was actually run.

## 1. Where things are (final layout)

| Path | Owner | Purpose |
|---|---|---|
| `navigation/` | Team 2 | models, map JSON, Dijkstra/A*, localization (tag DB, tracker), guidance, engine. **+ `destinations.py`, `localization/status.py`** |
| `vision/`, `application/navigation_controller.py`, `cli_main.py` | Team 2 | desktop OpenCV-window CLI (kept, fixed) |
| `src/` | Team 1 | YOLO, MiDaS, distance, CLIP, OCR, faces, low-light, Vosk voice, Qwen intent (+ standalone `src/main.py`) |
| `assistive/` | shared (new) | orchestrator, HTTP server, contracts, command router, safety, perception/voice adapters |
| `frontend/index.html` | shared (new) | browser UI |
| `tests/` | both | 131 test cases (39 original + 92 new; 1 expected-failure documenting a map data issue) |
| `legacy/` | - | superseded/stale code, see `legacy/README.md` |

## 2. Baseline (before any change)

* `pytest`: **34 of 39 failed on Linux** - code uses campus `"TIET"`, folder is `tiet` (works on Windows/macOS only).
* No frontend existed. `application/{context,destination,voice}_controller.py` were empty files.
* `central_engine.py` imported a module that does not exist; `requirements.txt` listed only `requests`.

## 3. Defects found and fixed

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | `graph_loader.py`, `tag_database.py` | case-sensitive paths -> 34 failing tests / crash on the DGX | case-insensitive path resolution |
| 2 | `guidance_engine.advance_to_route_index` | active instruction **never advanced** past the first one and `arrived` never fired (off-by-one + forward-only) | deterministic seek: at route node *k* the active instruction is *k* |
| 3 | `instruction_generator.py` | `lift`/`stairs` edge type used for the same-floor walk to the lift gave **"Take the lift to Floor 0"** before reaching it and again after leaving it | vertical wording only when the floor changes |
| 4 | `tracker.py` | last pose returned forever, no age; single far tag silently rejected (CSED tags are 5-9 m apart, limit was 5 m) -> user could get stuck | freshness (FRESH/STALE/LOST), graph-neighbour acceptance, 3-sighting confirmation for far jumps |
| 5 | `apriltag_localizer.py` | an unregistered tag id raised `KeyError` | unknown ids ignored, reported |
| 6 | `aliases.json` | keys `elevator_1_gf/_ff` match no node, so "lift"/"elevator" aliases never applied; aliases never loaded at all | keys fixed, aliases loaded onto nodes; extra aliases added (additive) |
| 7 | `graph_loader.py` | `accessible` flag in map JSON ignored | now loaded (planner still does not use it) |
| 8 | controller | typed text passed to planner as node id | `DestinationResolver` |
| 9 | `src/fusion/distance_estimator.py` | MiDaS output is unnormalised (hundreds); thresholds 0.6/0.3 made **everything "very close"** | per-frame percentile normalisation; documented as relative only |
| 10 | `src/vqa/clip_verifier.py` | softmax over one prompt is always 1.0 -> the `>0.25` gate rejected nothing | compared against distractor prompts; **off by default, untested** (no weights) |
| 11 | `src/face/face_detector.py` | hard-coded `/usr/local/share/opencv4/...` path | uses `cv2.data.haarcascades`, falls back to old path |
| 12 | `NavigationEngine.stop_navigation` | always wiped the tracked pose | optional `reset_localization=False` (default unchanged) |
| 13 | tag detection | `pupil-apriltags` detector crashed the process intermittently when created repeatedly / used from threads | one shared detector, serialised calls |

## 4. Feature-status table

Legend: **T** implemented + automated test · **V** verified manually/browser · **U** implemented, *not* run (needs weights/hardware) · **P** partial · **X** not done.

| Feature | Status | Evidence / note |
|---|---|---|
| Map loading, multi-floor graph, aliases | T | `test_map_integrity`, `test_multifloor_navigation` |
| Dijkstra planner (A* also present) | T | planner tests; unreachable/unknown/blocked handled |
| Destination resolution (aliases, typos, floors, ambiguity) | T | `test_destinations_commands` |
| Command router (EN + Hinglish/Devanagari verbs) | T | |
| AprilTag detection (pupil + OpenCV fallback) | T, V | synthetic JPEG tags + browser fake-webcam; 20 printable tags round-trip |
| Localization state (none/fresh/stale/lost) | T | `test_status_and_tracker`, `test_service_flow` |
| Route following, reroute, arrival, stop/repeat/where-am-I | T, V | full 8-node two-floor route walked |
| Pose from tag **geometry** (6-DoF, heading) | **X** | pose = tag's node; heading is not estimated, first instruction has no turn |
| Frame quality (dark/blur) warnings | T | |
| Obstacle warnings from detections | T (fake detections) | thresholds are heuristics, unvalidated |
| Browser frontend (camera, voice, map, picker, speech) | V | Chromium: fake webcam + AprilTag, simulated walk, mobile width |
| HTTP API + Team 1 `/frame`,`/status`,`/output.jpg`,`/video_feed` | T | |
| YOLOv8n detection, MiDaS depth, EasyOCR, faces | **U** | wiring tested with fakes; real models not run |
| Vosk Hindi/English ASR, Qwen intent, emotion/user-state | **U** | wiring tested with fakes. Emotion/user-state are returned but drive no behaviour |
| Browser mic -> server (16 kHz PCM) | **U** | code path only; no microphone here |
| Spoken output | P | uses browser `speechSynthesis` (offline only if the OS voice is installed). Verified the events; audio not heard |
| Depth in navigation | X | depth only feeds relative "very close" for warnings |
| Sentence-Transformer matching | X (by design) | alias+fuzzy rules suffice for ~20 names; hook documented in `destinations.py` |
| Offline operation test | X | lite mode has no network dependency by design; full mode needs cached weights |
| Quantitative evaluation (mAP, pose error, latency, task success) | **X** | nothing measured - do not cite numbers |

## 5. Known issues / decisions for the team

1. **Map data:** `lift_1 -> corridor_ff` is 3 m but coordinates say 6.3 m (marked `xfail` in `test_map_integrity`). Edge lengths drive routing, coordinates drive turn directions - measure on site.
2. Floor-change edges have distance 0; ETA ignores lift/stair time.
3. Stairs nodes are `accessible:false` but the planner still routes through them (no `avoid_stairs` mode).
4. `Instruction` for the first step has no turn ("Start and walk…") because heading is unknown.
5. `MiDaS`/`Qwen`/`CLIP` download from the internet on first use.
6. `output/speech_engine.py` (gTTS) needs internet; the frontend does not use it.
7. `tools/setup_dgx.sh` was copied, not reviewed.
8. Team 1's `src/main.py` and `assistive/perception.py` run the same pipeline in two places. Prefer the integrated server; `src/main.py` is untouched.
9. Reference Qwen is loaded twice by `DualLanguageVoiceManager` (intent + user-state); memory heavy.
10. No authentication on the HTTP API.
