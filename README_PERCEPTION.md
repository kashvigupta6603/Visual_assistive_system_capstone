# Perception module: how to get it fully working

What this is: Team 1's perception code (YOLOv8n, MiDaS, EasyOCR, faces) fixed and wrapped in one
`PerceptionPipeline`, with a check tool, a calibration tool, a test console in the browser, and 35 automated tests.

## What was wrong (and is now fixed)
| Problem in the original | Effect | Fix |
|---|---|---|
| Frame squashed to 416x416 | distorted objects, worse detection | aspect ratio kept (max side 640), YOLO letterboxes internally |
| MiDaS output not normalised before 0.6/0.3 thresholds | every object "very close" | per-frame normalisation; plus a size-based distance for people/furniture |
| Distance never calibrated | numbers meaningless | `tools/calibrate_distance.py` fits YOUR camera's field of view |
| OCR only inside book/laptop/tv/phone/stop-sign boxes | **can never read a door plate or room sign** | `read_text()`: full-frame OCR on demand |
| CLIP check took softmax over one prompt | always 1.0, rejected nothing | compared with distractor prompts; off by default; no git install needed |
| FaceRecognizer crashed with no enrolled faces | server error on the first face | returns "Unknown"; clear message if OpenCV 5.x |
| MiDaS `torch.hub` without `trust_repo` | can hang waiting for a keypress on a server | `trust_repo=True` |
| Hard-coded paths (`/usr/local/...`, `/workspace/...`, cwd-relative weights) | breaks on any other machine | path search from the project root |
| One failing model took everything down | | every component loads alone, failures explained with a fix hint |

**Design limit you must know:** YOLOv8n is trained on COCO. COCO has **no door, stairs, wall or sign class**, so this model
cannot detect them. It detects obstacles (person, chair, table, bench, ...). Doors and stairs are handled by the map and the tags.
If you need them visually, see "Doors and stairs" at the end.

## Step 1: install (30-60 min, needs internet once)
```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
# CPU laptop:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# NVIDIA GPU: use the command from https://pytorch.org/get-started/locally/
pip install -r requirements-perception.txt
pip install flask pytest
```
`yolov8n.pt` is already in the project root. Keep `opencv-contrib-python` below version 5.

## Step 2: check every component (the most important command)
```bash
python tools/check_models.py --image some_photo_with_a_person_or_chair.jpg
```
It prints your environment, loads each component, runs 3 frames, and shows time per stage. Every line starting with `FAIL`
tells you the cause and the fix. The first run downloads MiDaS and EasyOCR weights (internet needed once).
**Do not go further until `RESULT: object detection works`.** Paste me the whole output if anything fails.

| Typical message | Meaning | Fix |
|---|---|---|
| `missing package 'x': pip install x` | package not installed | run the command shown |
| `needs internet ONCE to download model weights` | MiDaS/EasyOCR first download | connect, rerun; after that it is cached (offline OK) |
| `GPU problem, try PERCEPTION_DEVICE=cpu` | CUDA out of memory / not available | `export PERCEPTION_DEVICE=cpu` |
| `file not found: yolov8n.pt` | weights missing | put the file in the project root |
| `cv2.face ... opencv-contrib-python>=4.8,<5` | OpenCV 5.x | `pip install "opencv-contrib-python>=4.8,<5"` |

## Step 3: see it working
```bash
python perception_server.py --cpu           # then open http://localhost:5001
```
Turn the camera on or choose a photo. Boxes are coloured by distance band (red = very close). **Read text** runs full-frame OCR.
The Components panel shows which models are ready; **Where the time goes** shows each stage. No models yet? `--fake` shows the UI with
invented detections under a red FAKE banner. Camera in a browser needs `localhost` or `--https`.

## Step 4: calibrate distance (1 hour, makes the numbers real)
Stand a person fully in view at 1, 2, 3 and 4 metres (3-5 photos each, same camera/resolution as the final system). Name files
`d1.0_a.jpg`, `d2.0_b.jpg`, ... then:
```bash
python tools/calibrate_distance.py --images calib_photos/ --label person
```
It prints estimated vs true distance and writes `calibration.json` (camera field of view and depth thresholds), loaded automatically.
Report the error table in the paper. Without calibration, never call the numbers measured.

## Step 5: speed settings
Look at "Where the time goes". On a CPU, MiDaS and OCR dominate. Knobs (environment variables):
`PERCEPTION_DEPTH_EVERY=3` (depth every 3rd frame), `PERCEPTION_OCR_EVERY=6`, `PERCEPTION_YOLO_IMGSZ=320`, `PERCEPTION_USE_DEPTH=0` (size-based distance only,
works for people/furniture), `PERCEPTION_USE_OCR=0`. A frame every 300-500 ms is enough for walking speed.

## Step 6: evaluate (needed for the paper)
```bash
python tools/benchmark_perception.py run --images my_photos/ --out perc_out/     # 50-100 indoor photos
# label perc_out/review.csv (correct = 1/0), list misses in perc_out/missed.csv
python tools/benchmark_perception.py score --out perc_out/
```
(Recall counts only what you list in missed.csv; say so in the paper.)

## Step 7: connect to the navigation frontend
`integration/assistive_adapter.py` gives `PipelinePerception`, a drop-in for the navigation server's perception backend. It is **untested**
because the navigation repo was not available. Upload `indoor-guide.zip` and I will wire it, test it, and add the perception panel to that frontend.

## Faces (optional, off by default)
`python perception_server.py --faces`. Put 5-10 clear photos per person in `src/face/known_faces/<name>/`. Enrol only people who agreed.
For better detection download `face_detection_yunet_2023mar.onnx` (opencv_zoo) into `models/`.

## Doors and stairs (decision needed)
| Option | Effort | Notes |
|---|---|---|
| A. Do not detect them visually; use the map and tags | 0 | recommended for the deadline; say so in the paper |
| B. YOLO-World (open vocabulary: "door", "stairs") | 1 day | ultralytics `YOLOWorld`, extra download, slower on CPU, needs testing on your photos |
| C. Fine-tune YOLOv8n on a door/stairs dataset | 2-3 days | needs a GPU and a labelled dataset |

## Files
`src/perception/pipeline.py` (the module), `config.py` (settings), `types.py` (output contract), `fake.py`, `draw.py`;
fixed originals in `src/vision|depth|fusion|face|vqa|shared`; `perception_server.py` + `frontend_perception/`; `tools/check_models.py`,
`tools/calibrate_distance.py`; `tests/perception/` (35 tests; they use fake models, so they prove the logic, not the neural networks).

## What is verified and what is not
Verified here: all logic around the models (35 tests), the server API, and the web page in a real browser (fake mode).
**Not verified:** YOLO, MiDaS, EasyOCR, CLIP and face models running for real. This environment had no torch or weights. That is exactly what
`tools/check_models.py` does on your machine.
