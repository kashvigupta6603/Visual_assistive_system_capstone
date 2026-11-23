# Indoor Guide - indoor navigation & assistance for visually impaired users

One pipeline joining **Team 1** (perception, voice) and **Team 2** (AprilTag
localization, graph planning, guidance) with a **browser frontend**.

```
 phone / laptop browser (frontend/index.html)
   camera frames ──POST /frame──┐        typed or spoken request
   microphone ───POST /api/voice┤        ──POST /api/command──┐
                                ▼                             ▼
                      assistive/service.py  (the orchestrator)
        ┌───────────────┬──────────────────┬──────────────────────┐
   TagDetector     Perception (Team 1)   CommandRouter ─ DestinationResolver
   (AprilTag)      YOLO·MiDaS·OCR·faces   (+ Qwen/Vosk intent on voice)
        ▼               ▼                          ▼
  LocalizationEngine  SafetyMonitor         NavigationEngine (Team 2)
  FRESH/STALE/LOST    (obstacle warnings)   Dijkstra · guidance · reroute
        └───────────────┴─────── events ───────────┘
                         ▼
            spoken by the browser (speechSynthesis) + shown on screen
```

## Quick start (laptop, no GPU, nothing to download)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tools/make_tags.py                              # print tags/sheet.png (see "Tags")
python run.py --mode lite                              # open http://localhost:5000
```
In the page: type *take me to lab 3*, then either show the printed tag to the
camera, or use **Simulate scan** (clearly labelled SIMULATED) to walk the route.

Tests: `pip install -r requirements-dev.txt && python -m pytest`

## Modes

| Mode | What runs | Use it for |
|---|---|---|
| `lite` | AprilTags, planning, guidance, frontend, frame-quality checks | laptop, demos, anything without GPU |
| `full` | + YOLOv8n, MiDaS depth, EasyOCR, faces, Vosk voice, Qwen intent | DGX / GPU server |
| `auto` (default) | `full` if torch + ultralytics import, else `lite` | |

Each Team 1 component loads independently; a missing model disables only that
feature and is shown under **System** in the page and at `/api/health`.

## Full mode on the DGX

1. `pip install -r requirements-dgx.txt` (pinned by Team 1). `yolov8n.pt` is at the project root.
2. Put Vosk models in `models/` (they were removed from the zip): `vosk-model-hi-0.22`, `vosk-model-en-us-0.22`
   (or point `ASSISTIVE_HINDI_MODEL` / `ASSISTIVE_ENGLISH_MODEL` elsewhere).
3. `python run.py --mode full --https`
4. **Camera/microphone in a browser need a secure context.** Either use `--https`
   (self-signed: accept the warning once) or tunnel so the browser sees `localhost`:
   `ssh -L 5000:localhost:5000 user@dgx` then open `http://localhost:5000`.
5. First run downloads MiDaS (torch.hub), Qwen and CLIP weights; **offline use needs them cached first**.

Team 1's standalone script (`python -m src.main`, laptop `webcam_client.py`/`mic_client.py`) is
unchanged, but those two client files were not in the repository, and this server replaces that flow.

## Voice commands

Navigation commands are rule-based (fast, offline, never hallucinated); other questions go to Team 1's Qwen parser when available.

`take me to lab 3` · `where is the lift` · `I want to go to the cafe` · `lab 1 le chalo` · `where am I` · `repeat` · `stop` ·
`what's around me` · `is there a chair` · `read this` · `how far is the door`.
Ambiguous names (*washroom*) get a numbered question; answer "2" or the name.

## Tags

`python tools/make_tags.py` writes `tags/tag_01.png … tag_20.png` and `tags/sheet.png` (tag36h11, ids from
`apriltags.json`). Print each at a known size (≥ 10 cm), matte paper, white border intact, at camera height near the place it names.
Detecting a tag tells the system **which node you are at**, not your exact position in the room.

## Configuration

`ASSISTIVE_MODE`, `ASSISTIVE_PORT`, `ASSISTIVE_CAMPUS`, `ASSISTIVE_BUILDING`, `ASSISTIVE_MAPS_ROOT`, `ASSISTIVE_USE_DEPTH`,
`ASSISTIVE_USE_FACES`, `ASSISTIVE_USE_CLIP`, `ASSISTIVE_VOICE`, `ASSISTIVE_VOICE_EMOTION`, `ASSISTIVE_ALLOW_SIMULATION`
(see `assistive/config.py`). Navigation thresholds (pose freshness, reroutes, …) are in `navigation/config/navigation_config.py`.

## API

`POST /frame` · `GET /api/state|map|destinations|events?since=N|health` · `POST /api/command|voice|navigate|stop|repeat|reset|simulate/tag`
· Team 1 compatibility: `GET /status|/output.jpg|/video_feed`. Details in `docs/INTEGRATION.md`.
**There is no authentication** - use a trusted network or the SSH tunnel.

## Safety

This is an assistive aid, not a safety system. It can miss obstacles and misread tags; a graph route does not mean the
physical path is clear; the position is the *last tag seen*, so guidance is withheld when it is stale (>8 s flagged, >30 s
lost). Distance words ("very close") are relative and uncalibrated. It has not been evaluated with users.

## Documents

`docs/AUDIT.md` - what was found, what changed, feature-status table, what is NOT verified.
`docs/INTEGRATION.md` - interface contracts, coordinate frames, error handling.
