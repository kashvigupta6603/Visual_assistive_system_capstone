# legacy/

Code kept for reference that is **not used** by the integrated system.

| File | Why it is here |
|---|---|
| `central_engine.py` | Imports `navigation.navigation_engine`, which does not exist (the engine moved to `navigation/engine/`). Used a hard-coded `if "washroom" in text` destination rule and the Ollama/llama3 path. Superseded by `assistive/service.py`. |
| `command_understanding/` | Ollama + llama3 prompt pipeline used only by `central_engine.py`. Its response parser returns a different schema (`decision/instruction`) than its prompt asks for (`response/reason`). Needs `ollama serve`. |
| `config.py` | Ollama URL/model for the above. |
| `utils/tag_mapping.py`, `utils/coordinates.py` | An older 0-13 tag numbering and node set (`corridor_left`, `exit_gate`, …) that **contradicts** `navigation/maps/tiet/csed/apriltags.json` (ids 1-20). The map JSON is the source of truth. `tag_mapping.py` also defines key `8` twice. |
| `webcam_server.py` | Team 1's first frame receiver (saves `latest_frame.jpg`). Replaced by `POST /frame` in `assistive/server.py`. |
| `test_apriltag_detector.py`, `test_camera.py` | Manual webcam scripts (need a camera and a window), not automated tests. |
