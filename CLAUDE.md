# CLAUDE.md: Restaurant Intelligence System (B2B)

Working reference for anyone (human or AI assistant) picking up this project. Read this first, then the SRS (`Software Requirements Specification: Restaurant Intelligence System (B2B)`, v0.1 draft, Nov 19 2026) before designing anything.

Last updated: Dec 13, 2026. Phase 2 code complete, blocked on footage. 222 tests passing.

---

## 1. What we are building

A computer-vision system for restaurants. Live CCTV (RTSP) feeds go to an **edge device** inside the restaurant. The edge device detects people, tracks the status of each table (vacant / occupied / needs cleaning), and measures service timing. It sends **only structured events, never video**, to a backend. The backend powers a web dashboard, staff notifications, and analytics.

Out of scope: the B2C consumer map/app, pricing, sales, POS integration, and any facial recognition or identification of individual customers.

### Pipeline

```
Camera (RTSP) -> Edge: stream reader -> detector -> tracker -> zone + state logic -> event publisher
              -> Backend: ingest API -> event store -> analytics + notifications -> dashboard / staff devices
```

### Goals by phase (SRS section 10)

| Phase | Deliverable | Acceptance |
|---|---|---|
| **1. Occupancy prototype** | Detector, tracker, zone drawing, state machine, event log, tested on sample video | Correct vacant/occupied states on test videos, no flicker at default settings |
| 2. Cleaning + table status | Fine-tuned cleaning classifier, "needs cleaning" events | Meets NFR-5 (85% cleaning accuracy) on held-out pilot footage |
| 3. Platform | Edge-to-backend pipeline, dashboard, notifications, accounts, multi-camera | Live pilot demo; NFR-1 and NFR-4 met |
| 4. Service monitoring | Staff classifier, response-time metrics, waiting alerts | Meets NFR-6; response times match manual spot checks |
| 5. Behavior signals + extras | Rule-based attention / bill-request estimates, anonymized feed, feedback capture | Signals shown as estimates; feedback data collected |

**We work phase by phase. Do not jump ahead.**

---

## 2. Decisions already made (do not relitigate)

- **Detector:** RF-DETR, Nano to Large sizes only (Apache 2.0). Fine-tune from pretrained weights; never train from scratch. Skip XL/2XL (believed to carry a different license; verify before ever using).
- **No AGPL components.** Ultralytics YOLO is excluded. Before adopting any library, model, or dataset: state its license and flag anything not clearly permissive for commercial closed-source use.
- **Privacy:** video is processed on the edge device only. Events contain table IDs, states, counts, and timestamps, never images or personal identifiers. No facial recognition, ever. Optional debug image capture must be off by default, time-limited, and require an authorized user (NFR-17).
- **Attention / bill-request detection:** rule-based estimates in v1 (no public training data). Always labeled as estimates and dismissible.
- **Staff vs. customer:** starts with uniform-based classification.
- **Training data:** public Roboflow Universe datasets (each license reviewed individually) plus footage from the pilot restaurant (with written permission).
- **Stack (proposed, can change after benchmarking):** Python (vision + backend), PyTorch, RF-DETR, OpenCV, supervision, FastAPI, PostgreSQL, TypeScript/React dashboard, Docker on the edge.

### Tracker (adopted)
- **Tracker:** ByteTrack from Roboflow's separate `trackers` package, version 2.7.0, Apache 2.0 (confirmed with `pip show`). Needed because supervision 0.32.0 no longer exposes `ByteTrack`. Do **not** install the similarly named `tracktors` package (looks like a lookalike).

---

## 3. Developer environment

- OS: Windows 11. **No NVIDIA GPU**, so PyTorch runs CPU-only on the dev machine. Measured RF-DETR Nano speed on CPU: **~406 ms/frame mean, 1594 ms max** (measured Dec 1 2026 on data/sample.mp4 at 3 sample fps, 30 frames). Max sustainable throughput is ~2.5 fps; at 3 fps requested the pipeline runs at **0.78× real time** — slower than the source. The bottleneck is detection on CPU; speed benchmarks against NFR-2 (4 cameras at 5 fps each) must wait for real edge hardware.
- Python **3.11.9** in a virtual environment at `C:\Users\nafis\ris\.venv`. (Python 3.12.6 and 3.14.0 are also installed on the machine; do not use them for this project.)
- Editor: VS Code with the Microsoft Python extension; interpreter set to the `.venv` one.
- Project folder: `C:\Users\nafis\ris`

### Commands (PowerShell, from the project folder)

```powershell
.\.venv\Scripts\Activate.ps1                 # prompt should show (.venv)
$env:PYTHONPATH = "src"                       # needed in every new terminal for python -m runs
pytest -v                                     # run all tests

python -m ris_edge.smoke_detect data/sample.mp4 20        # detector smoke test, saves data/out/frame0.jpg
python -m ris_edge.draw_zones data/sample.mp4 5           # draw table zones -> data/zones.json (option: --camera cam_2)
python -m ris_edge.run_video data/sample.mp4 --verbose    # full pipeline -> data/out/events.jsonl
python -m ris_edge.run_video data/sample.mp4 --sample-fps 3 --track   # same, counting tracked people
python -m ris_edge.run_video data/sample.mp4 --cleaning   # enable cleaning pending-verdict path
python -m ris_edge.smoke_track data/sample.mp4 3          # tracker smoke test: prints each new track id
python -m ris_edge.run_video data/sample.mp4 --sample-fps 3 --reverse --leave-s 5   # leave-path test

# Crop extractor — one-time setup, then run per session:
#   mkdir data\raw, data\zones_dir; copy zones.json -> data\zones_dir\<session>.json
#   name videos data\raw\<session>_<table>_<state>_<n>.mp4  (state = clean|notclean)
#   OR use --label to override state (for sample.mp4 without renaming):
foreach ($t in @("T1","T2","T3","T4","T5","T6")) { Copy-Item data\sample.mp4 "data\raw\sample_${t}_clean_1.mp4" }
Copy-Item data\zones.json data\zones_dir\sample.json
python -m ris_edge.extract_crops data\raw --zones-dir data\zones_dir --out data\cleaning --every-s 2 --label clean
python -m ris_edge.extract_crops data\raw --zones-dir data\zones_dir --out data\cleaning --every-s 2 --label clean --contact-sheet data\out\contact.jpg

# Preflight — check a clip before filming a full session:
python -m ris_edge.preflight_check data/sample.mp4 data/zones.json
python -m ris_edge.preflight_check data/sample.mp4 data/zones.json --save-crops data/out/preflight

# Footage manifest — validate naming and balance before extracting crops:
# Note: exits 1 on any warning or rejection, so do not add it to CI.
# Run it manually before each extract_crops run.
python -m ris_edge.footage_manifest data\raw --zones-dir data\zones_dir
python -m ris_edge.footage_manifest data\raw --zones-dir data\zones_dir --min-sessions 3
```

`draw_zones` keys: left-click adds a point, **Enter** (or `n`) closes a table, `u` undoes a point, `s` saves (and closes an unfinished polygon), `q`/Esc quits.

`run_video` options: `--zones`, `--out`, `--sample-fps` (default 1.0), `--seat-s` (10), `--leave-s` (60), `--cleaning` (enable the pending-verdict cleaning sub-state; default off — no classifier is wired yet), `--location`, `--max-seconds`, `--max-retries` (RTSP: consecutive failed connects before giving up; default retry forever), `--track` (count tracked people via ByteTrack instead of raw detections), `--reverse` (replay the clip's detections backwards to exercise the leave path; not combinable with `--track`), `--verbose` (prints people per table at each sample). The first argument may be a video file or an `rtsp://` URL. Ctrl+C, or running out of retries, ends a run with the usual summary. For RTSP sources the model is loaded before the camera is opened, and a background reader thread keeps the latest frame in a single slot so a slow pipeline always gets the newest frame rather than a queued one.

### RTSP local test rig (verified Nov 29 2026)

**MediaMTX** v1.21.0 (MIT, from https://github.com/bluenviron/mediamtx/releases, `windows_amd64.zip`) at `C:\tools\mediamtx\mediamtx.exe`. **FFmpeg** 9.1 (gyan.dev full build, GPL) installed via `winget install Gyan.FFmpeg`. Both are **dev-only test tools**: FFmpeg's GPL license means it must never be added to the project, its dependencies, or the edge Docker image. OpenCV's bundled FFmpeg (LGPL) is a separate, already-tracked concern.

```powershell
# 1. Start the RTSP server (separate terminal)
C:\tools\mediamtx\mediamtx.exe

# 2. Publish the sample clip in a loop as a fake camera (second terminal)
ffmpeg -re -stream_loop -1 -i data\sample.mp4 -an -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1

# 3. Run the pipeline against it
$env:PYTHONPATH = "src"
python -m ris_edge.run_video rtsp://localhost:8554/cam1 --sample-fps 3 --max-retries 10 --max-seconds 180

# 4. Orchestrated reconnect tests (starts/stops the publisher itself; ~10 min)
python scripts\rtsp_reconnect_tests.py
```

`-c copy` works on this clip (H.264 already). The clip loops every ~43 s; at each loop boundary FFmpeg briefly drops the connection (~2 s) so the pipeline logs an offline/online pair and keeps going; that is expected and exercises the reconnect path. Harmless `h264 ... co located POCs unavailable` warnings appear on stderr at loop boundaries; they do not affect events.

### Installed packages of note

| Package | Version | License | Notes |
|---|---|---|---|
| pytest | 9.2.0 | MIT | tests |
| opencv-python | 5.1.0.95 | Apache 2.0 (OpenCV itself); bundled `opencv_videoio_ffmpeg510_64.dll` is **LGPL-2.1** (confirmed Dec 1 2026 from wheel's LICENSE-3RD-PARTY.txt) | Dynamic link only; see section 11 for shipping obligations |
| torch, torchvision | CPU build | BSD-3 | installed from the PyTorch CPU index |
| rfdetr | 1.12.1 | Apache 2.0 | `pip show` confirms; model weights cached in `C:\Users\nafis\.roboflow\models\` |
| supervision | 0.32.0 | MIT (believed; `pip show` License field is empty, **verify on its repo**) | dependency of rfdetr; no longer includes ByteTrack |
| trackers | 2.7.0 | Apache 2.0 | ByteTrack; confirmed with `pip show` |

---

## 4. Repository layout

```
ris/
  CLAUDE.md                 # this file
  pyproject.toml            # project metadata + pytest config (pythonpath=src, testpaths=tests)
  src/ris_edge/
    __init__.py
    events.py               # Event dataclass + SRS-shaped to_dict()
    state_machine.py        # TableStateMachine, StateConfig, TableState
    zones.py                # point_in_polygon, TableZone, load_zones (JSON)
    zone_builder.py         # PolygonBuilder: click-collection logic for the zone tool (no GUI code)
    draw_zones.py           # OpenCV window to draw zones on a video frame -> data/zones.json
    video.py                # FrameSource: file / RTSP frame sampling, RTSP reconnect with backoff, credential redaction
    detector.py             # PersonDetector (RF-DETR Nano) + foot_points()
    tracking.py             # PersonTracker: ByteTrack wrapper, returns (track_id, foot point)
    pipeline.py             # TablePipeline: zones + one state machine per table
    event_log.py            # JsonlEventLog: append events as JSON lines
    run_video.py            # CLI: video -> detector -> zones -> state machines -> events.jsonl
    smoke_detect.py         # manual script: run detector on a video, save annotated frame
    smoke_track.py          # manual script: run detector + tracker, print each new track id with its table
    extract_crops.py        # CLI: extract labelled table crops from training videos -> data/cleaning/
    train_cleaning.py       # CLI: session-split -> MobileNetV3-Small features -> LogisticRegression -> metrics.json + model
    cleaning_classifier.py  # CleaningClassifier (joblib model + injectable backbone); StubCleaningClassifier for tests/pipeline
    preflight_check.py      # CLI: check a clip for resolution, crop size, sharpness, brightness before filming
    footage_manifest.py     # CLI: validate footage folder naming, session balance, zones coverage
  tests/
    test_state_machine.py
    test_zones.py
    test_zone_builder.py
    test_video.py
    test_detector.py
    test_pipeline.py
    test_extract_crops.py
    test_train_cleaning.py
    test_preflight_check.py
    test_footage_manifest.py
    test_run_video_cleaning.py
  data/
    sample.mp4              # local test video (not committed; see section 8)
    zones.json              # 6 table polygons (T1-T6) drawn on sample.mp4
    out/                    # frame0.jpg, events.jsonl
  scripts/                  # manual test tooling (not part of the ris_edge package)
    rtsp_reconnect_tests.py  # orchestrated live-stream reconnect tests (~10 min, needs MediaMTX+FFmpeg)
    check_licenses.py        # print licence metadata for all installed packages (re-run after dep changes)
    check_weights_meta.py    # print MobileNetV3-Small weights URL and meta (licence verification helper)
    make_contact.py          # one-off: build contact.jpg from an existing crops directory
    video_info.py            # one-off: print fps/duration/resolution of a video file
  LICENSE_REGISTER.md        # full licence register with verification sources and shipping checklist
```

Design rule: **state machine, pipeline and event logic are plain, tested modules, separate from video and model code.**


---

## 5. What is built so far

### Events (`events.py`)
Frozen `Event` dataclass (type, table_id, location_id, timestamp, payload, uuid event_id). `to_dict()` matches the SRS example: `event_id, type, location_id, table_id, timestamp (UTC, "...Z"), payload`.

### State machine (`state_machine.py`)
- States: `vacant`, `occupied`, `needs_cleaning`. Internal sub-state `_pending` (not a public `TableState`) sits between OCCUPIED and the two clean/dirty exits; the public state stays OCCUPIED during pending.
- Input: `update(now, person_count, clean_observation=None)`. Time is **passed in**, never read from the clock.
- Debouncing (SRS 3.2): vacant → occupied after presence holds for `seat_confirm_s` (default 10 s); occupied → pending/needs_cleaning after absence holds for `leave_confirm_s` (default 60 s).
- `cleaning_enabled` (class default **True**; `run_video` CLI default **False** via `--cleaning` flag):
  - `False`: after leave-confirm → NEEDS_CLEANING immediately; only `confirm_cleaned()` returns to VACANT.
  - `True`: after leave-confirm → enter PENDING sub-state. The pipeline calls the classifier on empty-zone frames and passes `clean_observation` per frame. `clean_confirm_n` (default 3) consecutive agreeing observations resolve to VACANT (`table_cleaned`) or NEEDS_CLEANING (`table_needs_cleaning`). `classify_timeout_s` (default 15 s) forces NEEDS_CLEANING if no verdict arrives. `None` observations are ignored (streak unchanged). If anyone appears during PENDING, it is cancelled and the absence timer resets.
- `confirm_cleaned(now)` manual override: NEEDS_CLEANING → VACANT, emits `table_cleaned` with `source="manual"`.
- `set_state(new_state, now)` manual override: any state → given state, emits the normal arrival event with `source="manual"`, clears PENDING.
- `reset_pending()` clears debounce timers and cancels PENDING (call after a camera outage).
- `wants_observation` property: `True` only while in PENDING sub-state; used by the pipeline to know when to pass classifier results.
- Events emitted: `table_seated` (with `people_count`, `occurred_at`, `source`; adds `from_state="needs_cleaning"` when re-seated from dirty), `table_vacated` (with `occupied_s`, `occurred_at`, `source`), `table_needs_cleaning` (with `occurred_at`, `source`), `table_cleaned` (with `vacated_to_clean_s`, `vacated_at`, `occurred_at`, `source`).
- Known behavior: `people_count` in `table_seated` is a snapshot at the instant the seat timer completes — it can under-count when diners arrive one at a time.

**Timestamp conventions:**
- `Event.timestamp` — **confirmation time**: the instant the debounce timer completes and the transition fires (UTC, second precision in `to_dict()`). This is what the SRS event clock records.
- `payload["occurred_at"]` — **real start time**: when the underlying condition actually began (diner arrived, last person left, table vacated). For manual overrides (`set_state`, `confirm_cleaned`) `occurred_at == timestamp` because the override is instantaneous.
- `payload["vacated_at"]` on `table_cleaned` only — the moment the table was vacated (identical to the `occurred_at` on the matching `table_vacated`). Kept as a distinct named field because it records a past event, not when cleaning was confirmed.

### Zones (`zones.py`, `zone_builder.py`, `draw_zones.py`)
Ray-casting `point_in_polygon` (handles concave shapes), `TableZone.count_inside(points)`, and `load_zones(path)` from JSON with validation (at least 3 points, no duplicate ids). File shape:

```json
{"camera_id": "cam_1", "tables": [{"id": "T1", "camera_id": "cam_1", "capacity": 0, "polygon": [[x, y], [x, y], [x, y]]}]}
```

`draw_zones` lets an installer draw polygons on a snapshot (FR-2.1) and stores a camera id with every table (`--camera`, default `cam_1`). `load_zones` accepts a file-level `camera_id` with an optional per-table override, and defaults to `cam_1` when the file has none, so older zone files still load. Capacity is saved as 0 (no UI for it yet). Events do not carry the camera id (the SRS event format has no such field).

### Video input (`video.py`)
`FrameSource(source, sample_fps)` yields `(timestamp_s, frame)` from a video file or `rtsp://` URL. Files use video time (frame_index / native fps); live streams use seconds since start. **FrameSource reconnect (FR-1.3), now verified against a real RTSP stream** (MediaMTX + FFmpeg loop of sample.mp4, Nov 29 2026): if a live stream drops or cannot be opened, it retries with exponential backoff (0.5 s doubling up to a 30 s cap by default), logs the outage and recovery, records each outage in `self.outages` as `(start_s, end_s)`, and fires optional `on_offline(t)` / `on_online(t, outage_s)` callbacks. `max_retries` (consecutive failed connection attempts) ends it with `ConnectionError`; `None` retries forever. Stream URLs are passed through `redact_source()` before logging so `user:password@` never reaches a log (NFR-14).

**OpenCV timeouts (verified on this install, Nov 29 2026):** without explicit settings, `cv2.VideoCapture` on an unreachable RTSP server blocks **~42 s** per open attempt (OpenCV's FFmpeg backend default interrupt is ~30 s, plus connect time), and a stalled stream blocks `grab()` **~30 s** per call. Measured with MediaMTX 404-ing and with a suspended FFmpeg publisher. Fix now in `FrameSource`: `open_timeout_ms` (default 10 000) and `read_timeout_ms` (default 15 000) are passed via `cv2.VideoCapture(url, cv2.CAP_FFMPEG, params=[CAP_PROP_OPEN_TIMEOUT_MSEC, v, CAP_PROP_READ_TIMEOUT_MSEC, v])` — both properties (ids 53 / 54) exist in this OpenCV build and work; a 5000 ms open timeout measured exactly 5.0 s. With `read_timeout_ms=5000` and the publisher suspended, `grab()` returned False within ~10 s (two timeout cycles: the first timeout fires, one or two stale buffered frames may still come back True, then the capture fails) and the reconnect loop took over — **the silent-stall gap is closed**. A file source is still opened with plain `cv2.VideoCapture(path)` (default MSMF backend); the timeouts only apply to live RTSP. Set either to 0 to fall back to OpenCV defaults.

Verified live-stream behaviors (Nov 29 2026, all PASS via `scripts/rtsp_reconnect_tests.py`): connect + `table_seated` events on a live stream; mid-run publisher kill for 15–25 s → `Camera offline` / `Camera back online: ... (offline for N s)` and the run continues to its summary; an outage longer than `--leave-s 10` produced **no spurious `table_vacated`** on reconnect (debounce timers are reset by `reset_pending()` via the `on_online` callback; the clip restarts with empty tables and any later `table_vacated` comes ~leave-s after reconnect, which is legitimate); pipeline started with no publisher waits and connects when the publisher appears; `--max-retries 2` with no publisher exits with `Stopped: Could not connect to rtsp://localhost:8554/cam1 after 2 retries`, prints `0 events written`, and no traceback.

### Detector (`detector.py`)
`PersonDetector` wraps `RFDETRNano` (pretrained), returns `[x1, y1, x2, y2, conf]` for people. `foot_points(boxes)` returns the bottom-center of each box, the point tested against table zones. Verified on real footage: person class id `1` is correct (ids seen in the clip: 1, 62, 64, 67, 82); `predict()` accepts an RGB numpy array. RF-DETR prints a harmless "model is not optimized for inference" warning; revisit when benchmarking on edge hardware.

### Pipeline and event log (`pipeline.py`, `event_log.py`, `run_video.py`)
`TablePipeline.process(now, foot_points, clean_observations=None)` counts people per zone and updates each table's state machine, passing `clean_observations[table_id]` only to machines where `wants_observation` is True. `TablePipeline.wants_observations()` returns `{table_id: True}` for every table currently in the PENDING sub-state, so the run loop knows which tables need a classifier call. `TablePipeline.status(now)` returns each table's state and seconds in it. `TablePipeline.reset_pending()` clears every table's debounce timers and cancels any PENDING sub-state. `JsonlEventLog` appends events as JSON lines. `run_video` wires frames → detector → foot points → pipeline → log, deleting the previous log at the start of each run. `--cleaning` flag enables the PENDING sub-state; without a classifier wired in, tables will time out to NEEDS_CLEANING after `classify_timeout_s`.

### Tracker (`tracking.py`, `smoke_track.py`)
`PersonTracker.update(boxes)` wraps `ByteTrackTracker` from `trackers` and returns `[(track_id, foot_point)]`. The assumed API held on this setup: `tracker.update(sv.Detections)` returns detections with `tracker_id`. `run_video --track` counts tracked people instead of raw detections. Smoke test at 3 samples/s on the 50 s clip: 14 unique ids; times and positions of new ids fit roughly 8 to 10 real people (diners plus staff), so about 3 to 4 spurious ids from brief occlusions. No id switch affected an event.

### Crop extractor (`extract_crops.py`)
Extracts labelled JPEG crops for classifier training. Pure-logic functions (`parse_video_name`, `polygon_crop_rect`, `is_near_duplicate`, `_box_overlaps_rect`) are tested without the model. `process_video` returns `(list[CropRecord], ProcessStats)` with per-video kept/skipped counts. `make_contact_sheet` arranges up to 30 crops in a grid (OpenCV only, no new libraries).

**Person filter:** skips a frame if any detected box overlaps the padded crop rectangle (AABB test), not just foot-points inside the polygon. This correctly catches people sitting at or leaning over the table whose feet may be outside the polygon boundary.

**Near-duplicate filter:** skips a crop if its mean absolute pixel difference from the last kept crop of the same video is below `--dup-threshold` (default 4.0). Set to 0 to disable. A fully static clip at `--every-s 2` with the default threshold yields exactly 1 crop per table (only the first frame passes; all subsequent identical frames are skipped).

**Real run on `data/sample.mp4`** (Dec 13 2026): 43.4 s clip, 6 tables, `--every-s 2`, `--label clean`. Results across 6 tables (132 total candidate frames):

| Table | Kept | Skipped (people) | Skipped (near-dup) |
|---|---|---|---|
| T1 | 2 | 14 | 6 |
| T2 | 3 | 14 | 5 |
| T3 | 1 | 18 | 3 |
| T4 | 2 | 16 | 4 |
| T5 | 3 | 11 | 8 |
| T6 | 2 | 13 | 7 |
| **Total** | **13** | **86** | **33** |

T3 kept only 1 crop because people are present for most of the clip. Contact sheet saved to `data/out/contact.jpg`.

**Crop quality note:** the crop rect is the padded bounding box of the zone polygon, not the polygon itself. Corner tables (T6 especially) pick up wall/floor background in some tiles because the rectangle encloses the full polygon extent. This is acceptable for a classifier trained on the same zones; consider tighter masking if background leakage degrades accuracy.

### Labeling rule (cleaning classifier)

| Label | What it covers |
|---|---|
| `clean` | Bare table surface **or** the restaurant's normal pre-service setup: unused plates, glasses, cutlery, napkins, menus, condiment holders. The table looks ready for the next guest. |
| `notclean` | Any post-use mess: leftover food or drink, crumbs, spills, used napkins, wrappers, trash, or moved/stacked items that signal the table was recently used. |
| *(skip)* | Ambiguous frames — partial views, heavy shadow, motion blur, or cases where you genuinely cannot tell — are **not labeled**. Do not force a label; skip the crop. |

The boundary is staff intent: a table that a staff member would clean before seating the next guest is `notclean`; one they would seat a guest at immediately is `clean`. When in doubt, skip.

---

### Cleaning classifier (`train_cleaning.py`, `cleaning_classifier.py`)

**Training pipeline** (`train_cleaning.py`):
- `load_manifest(csv_path)` — reads `manifest.csv`, skips rows with unrecognised labels.
- `session_split(rows, holdout_sessions)` — splits by session name; raises `ValueError` if the same image path appears in both train and holdout (path-level leakage check), if no training rows remain, or if no holdout rows are found.
- `extract_features(paths, batch_size, backbone_fn)` — preprocesses images (resize 224×224, ImageNet normalise, CHW float32) and runs them through the backbone in batches. `backbone_fn` is injectable: pass a stub in tests to avoid loading the model.
- `train_head(X, y)` — fits `sklearn.Pipeline([StandardScaler, LogisticRegression(balanced, C=1.0, max_iter=1000)])`.
- `evaluate(clf, X, y, rows, split)` — returns `accuracy`, per-class `precision/recall/f1/support`, `confusion_matrix`, and `per_session_accuracy`.
- `main(manifest_path, holdout_sessions, out_dir, batch_size, backbone_fn)` — callable and CLI entry point. Saves `cleaning_head.joblib` and `metrics.json` to `out_dir`.

**Backbone:** MobileNetV3-Small (`torchvision`, BSD-3), IMAGENET1K_V1 weights (BSD-3, served from `download.pytorch.org`). Classifier head stripped (`model.classifier = Identity()`); feature dim = 576. Loaded lazily via `_default_backbone_fn()` — never imported in tests.

**Inference** (`cleaning_classifier.py`):
- `CleaningClassifier(model_path, threshold=0.7, backbone_fn=None)` — loads joblib model, preprocesses a single BGR image via `preprocess_single` (the same function used during training), runs backbone, calls `predict_proba`. Returns `(label, confidence)` or `None` if `confidence < threshold` (the `None` feeds directly into the state machine's `clean_observation` parameter).
- `StubCleaningClassifier(label, confidence, threshold)` — same interface, no model. Use in tests and pipeline smoke runs.
- **Default threshold = 0.7** — chosen arbitrarily as a starting point. There is no empirical basis for this value yet. Tune it from the precision-recall curve on real held-out footage once labelled data is available. A lower threshold accepts more borderline verdicts (fewer `None` → less timeout-forced NEEDS_CLEANING); a higher threshold rejects more (more `None` → more timeouts).
- `preprocess_single` is the **canonical preprocessing function** in `train_cleaning.py`. Both `_preprocess_images` (training) and `CleaningClassifier.predict` (inference) delegate to it. Any change to resize, channel order, or normalisation constants must happen in exactly one place.

**CLI:**
```powershell
python -m ris_edge.train_cleaning data/cleaning/manifest.csv --holdout-sessions s3 --out models/cleaning
```

**License note:** scikit-learn 1.9.1 (BSD-3), joblib 1.6.0 (BSD-3). Both approved for commercial use.

---

## 6. Test and validation status

### Automated tests
- **222 tests passing** (Dec 13 2026): occurred_at schema + four supporting tools (preflight check, footage manifest, license register).
  - +6 for `occurred_at` schema (`test_table_seated_auto_occurred_at_equals_first_presence`, `test_table_vacated_occurred_at_equals_first_absence`, `test_table_needs_cleaning_has_occurred_at`, `test_table_cleaned_has_occurred_at_equal_to_confirmation`, `test_manual_set_state_occurred_at_equals_now`, `test_manual_paths_source_is_manual`).
  - +32 for `test_preflight_check.py` (width_verdict, brightness/sharpness warnings, frame metrics, ZoneReport, analyse with injected frames, format_report).
  - +34 for `test_footage_manifest.py` (scan_clips, build_counts, check_missing_zones, check_session_count, check_single_class_tables, check_holdout_possible, validate end-to-end, format_report).
  - 150 after Phase 2 steps 3–4 (classifier wired into run_video, mask-outside crop extractor, preprocessing unity test, +13 run_video cleaning rows 7/8/9).
  - 131 after Phase 2 step 3 (classifier training pipeline, +24 `test_train_cleaning.py`).
  - 107 after Phase 2 step 1 + crop extractor + person filter fix.
- Previous count: 42 (Dec 1 2026).

### First end-to-end run on real footage
Test clip: 50 s, fixed high-angle camera, normal speed. Two people arrive, sit and are served; later a second group arrives, sits and is served. Nobody leaves. Run with default timers (10 s / 60 s), 1 sample/s:

- `table_seated` for **T3 at 23 s** (people_count 1) and **T6 at 42 s** (people_count 4). Correct tables, no flicker, no false events from staff walking past.
- `--verbose` showed T3 holds 2 people from about 35 s on; the count of 1 came from the second diner not having sat down yet at 23 s. One single-sample dip (T3: 2 -> 1 at 40 s) was absorbed by debouncing without any event.
- Final states: T3 and T6 occupied, everything else vacant.
- Re-run at 3 samples/s, plain and with `--track`: identical results in both modes (T3 seated at 22.7 s, T6 at 41.7 s, same final states). Tracking does not change occupancy in Phase 1; its value comes in Phase 4 (staff visits).
- Leave path, reversed replay (`--reverse`: detections replayed backwards so tables appear to empty). With `--leave-s 10`: T3 and T6 seated at 10 s, T6 vacated at 22.0 s. With `--leave-s 5`: T6 vacated 5 s earlier, at 17.0 s, and shows vacant for 26.3 s at the end of the 43.3 s clip, which is consistent. T3 did not vacate at `--leave-s 10` because its diners are present until near the end of the clip, so the timer outlasts it; T3 at `--leave-s 5` was confirmed: `table_vacated` with `occupied_s` 25.7 (seated at 10 s, last seen at about 35.7 s), and all six tables vacant at the end of the run. A reversed replay exercises the state machine on real detections but is not footage of people actually leaving.

### What this does and does not prove
It is a smoke test on **one short clip**, not a validation. It shows the pipeline works end to end and the seating path is right. It does **not** show: people actually leaving on real video (only a reversed replay so far), behavior over long periods, a second camera angle, or accuracy against NFR-4 (95% match to manual ground truth on sampled moments), which needs a ground-truth labeling method.

---

## 7. Current status and next step

**Phase 1 is complete. Phase 2 code is complete. Blocked on training footage.**

### Phase 2 status

All Phase 2 logic is built and tested (222 tests):
- State machine: cleaning pending sub-state, `table_needs_cleaning` / `table_cleaned` events, `occurred_at` schema.
- Classifier training pipeline: `train_cleaning.py` (session split, MobileNetV3-Small features, LogisticRegression head, metrics.json).
- Inference: `CleaningClassifier`, `StubCleaningClassifier`, wired into `run_video --cleaning`.
- Crop extractor: `extract_crops.py` with polygon masking, person filter, near-dup filter.
- Supporting tools: `preflight_check.py` (is the footage good enough?), `footage_manifest.py` (are the files correctly named and balanced?).

**Blocker:** no labelled training footage exists yet. Filming is in progress (food court, own footage).

**Phase 2 acceptance criterion:** NFR-5 — 85% cleaning accuracy on the held-out test session.

### Phase 2 footage decisions (do not relitigate)

- **No public datasets.** All reviewed Roboflow cleaning datasets were rejected or are unverified (see section 11). Own footage only.
- **No AI-generated training images.** Synthetic crops do not represent the actual camera angle, lighting, table surface, or polygon shape at the pilot site.
- **Filming location:** the food court (own premises, no additional permission needed).
- **Camera spec target:** ~1080p. Run `preflight_check.py` before every session; a crop width below 250 px means move the camera closer or reduce the number of tables per shot.
- **Naming convention:** `<session>_<table>_<clean|notclean>_<n>.mp4`. Each session is one continuous filming visit. Use `footage_manifest.py` to validate before extracting crops.
- **Holdout rule:** one full session is reserved for testing only — it must never appear in the training set. Choose the holdout session before training, name it clearly (e.g. `s_holdout`), and pass it to `--holdout-sessions`.
- **Minimum sessions before training:** 3 (one of which is the holdout). `footage_manifest.py` warns if fewer exist.

### Remaining Phase 1 loose ends (non-blockers)

1. Record the source and license of `data/sample.mp4` (TODO in section 9).
2. Get a real leaving-event clip (people actually walking away) to replace the reversed-replay stand-in.

---

## 8. Phase 1 requirement status

| ID | Requirement | Status |
|---|---|---|
| FR-1.1 | Ingest RTSP streams (M) | **Done and verified** (Nov 29 2026): pipeline connects, runs, and fires events on `rtsp://localhost:8554/cam1` (MediaMTX + FFmpeg loop of sample.mp4) |
| FR-1.2 | Accept video files (M) | Done |
| FR-1.3 | Reconnect after connection loss, log outage (M) | **Done and verified** (Nov 29 2026): backoff, outage log with credentials redacted, outage record, callbacks — all confirmed on a real local RTSP stream. Log lines: `Camera offline: ...`, `Camera back online: ... (offline for N s)`. OpenCV connect/stall timeouts now configured (10 s / 15 s defaults) so a dead camera cannot block the loop for 42 s. No spurious `table_vacated` on reconnect after outage > leave-s. `--max-retries` exits cleanly with a message and summary, no traceback. |
| FR-2.1 | Draw/edit/name/delete table zones on a snapshot (M) | Done (draw + name automatically; no edit/delete UI yet) |
| FR-2.2 | Store table id, zone, capacity, camera (M) | Done: id, zone, camera id (`cam_1` default, per file or per table); capacity is always 0 (no UI yet) |
| FR-3.1 | Detect people in each processed frame (M) | Done |
| FR-3.2 | Track people across frames, persistent ids (M) | Done: ByteTrack via `trackers`; `run_video --track` |
| FR-3.3 | Ignore detections outside areas of interest (S) | Covered implicitly by zones; no explicit area-of-interest |
| FR-3.4 | No facial recognition (M) | Compliant: nothing identifies individuals |
| FR-4.1 | Vacant/occupied per table via state machine (M) | Done; seating verified on the real clip, leaving verified on a reversed replay (T3 and T6) |
| FR-4.2 | Event on every state change with timestamp and table id (M) | Done |
| FR-4.4 | Record how long each table has been in its state (M) | Done: `TablePipeline.status()` printed at the end of `run_video`; `table_vacated` carries `occupied_s` |
| FR-4.5 | Debouncing against flicker (M) | Done, configurable |

Phase 1 acceptance (SRS section 10): correct vacant/occupied states on test videos with no flicker at default settings. Met for seating on one clip; leaving still to be shown on video.

---

## 9. Test footage notes

- `data/sample.mp4` is a free-license video chosen by the developer. **Record its source and license here** (not yet recorded): `TODO`.
- Good test footage for the state machine needs a **fixed camera at normal speed** with tables going empty -> occupied -> empty. Sped-up or moving-camera clips break the debounce timers and the fixed table zones.
- Watermarked stock previews (e.g. Shutterstock) are for local evaluation only: no fine-tuning, no sharing, not committed to a repo.
- Real restaurant CCTV needs written permission covering recording, storage, and a deletion date before it is collected (SRS open questions 1, 5, 6).

---

## 10. Known limitations and observations

- Staff count as presence at a table until Phase 4 (staff classifier). Example: a staff member wiping T1 at the start of the test clip.
- **Phase 2 known issue — false `table_seated` from cleaning staff:** a staff member cleaning a NEEDS_CLEANING table will trigger the seating timer (they are present in the zone for `seat_confirm_s`). This emits a spurious `table_seated` with `from_state="needs_cleaning"` and transitions the table to OCCUPIED, masking the dirty state until the staff member leaves and the table re-enters NEEDS_CLEANING. Fix requires Phase 4 staff detection so the state machine can ignore staff presence when in NEEDS_CLEANING.
- **T4 zone defect (open, Phase 1):** the T4 polygon as drawn in `data/zones.json` includes the floor aisle between the right-side tables. Two diners walking to T3/T6 briefly have foot-points inside the T4 boundary mid-stride; on the RTSP stream (slower than real-time on this CPU) this burst stretched past `seat_confirm_s=10 s` and fired a spurious `table_seated` for T4. The fix is to redraw T4 to cover only the floor area directly around T4's chairs, excluding the aisle. This requires running `python -m ris_edge.draw_zones data/sample.mp4` and saving a corrected `zones.json`. The state machine and pipeline logic are correct; the problem is zone geometry only.
- Zones T5 and T6 sit close together; a person in an overlap counts for both tables.
- Foot-point test: a seated person's feet may be hidden behind the table or chair, so zones should be drawn to include the floor around the chairs.
- `people_count` is a snapshot at seating time (see section 5); a smoothed, updated count belongs to FR-4.3 (Phase 2, should-have).
- Timer defaults (10 s / 60 s) are untuned; tune on pilot footage.
- Model weights download on first use (needs internet once).
- **Event timestamp fields** — `Event.timestamp` is the **confirmation time** (when the debounce timer completed). Each event also carries `payload["occurred_at"]`, which is the **real start time** of the underlying condition:
  - `table_seated`: `occurred_at` = when the first presence frame arrived (diner actually sat down).
  - `table_vacated`: `occurred_at` = when the last person was last seen (table actually emptied).
  - `table_needs_cleaning`: `occurred_at` = the vacate time, same value as the preceding `table_vacated.occurred_at`.
  - `table_cleaned`: `occurred_at` = the cleaning confirmation time (equals `timestamp`; cleaning is instantaneous). `vacated_at` on this event is a separate field recording when the table was vacated.
  - Manual overrides (`set_state`, `confirm_cleaned`): `occurred_at = now = timestamp`; there is no prior real-world start to record. `source = "manual"` distinguishes these.
  - **Use `occurred_at` for analytics** (e.g. true dining duration, true cleaning response time). **Use `timestamp` for notifications and event ordering** (it is always present, monotone, and matches the SRS event clock). Full field definitions are in the Timestamp conventions block in section 5.
- **Live RTSP path (reader thread) is validated by unit tests only; no clean end-to-end stream run was completed in Phase 1.** Re-test against the pilot camera in Phase 3. The claim that `CAP_PROP_OPEN_TIMEOUT_MSEC` is ineffective on Windows is unverified — it was observed to have no effect in one test session on this machine, but the root cause was not isolated. Verify on the pilot hardware before concluding either way.
- A stalled RTSP stream (no error, no frames) is now handled by `CAP_PROP_READ_TIMEOUT_MSEC` (default 15 s): when the publisher is suspended (TCP buffer drained), `grab()` blocks for `read_timeout_ms` then returns False, the reconnect loop fires, and the stream recovers after the publisher resumes. Verified experimentally (Nov 29 2026). Two timing caveats: (1) stall detection can take up to `read_timeout_ms` (default 15 s) before firing — tune lower if faster detection is needed; (2) outage start time is recorded when the failure is **detected** (first failed `grab()`), not when the stream actually stopped sending frames — the gap is at most `read_timeout_ms`. 10 s open / 15 s read are the defaults; tune per site if needed.

---

## 11. License register (keep updated)

| Item | License | Status |
|---|---|---|
| RF-DETR Nano to Large (code + weights) | Apache 2.0 | Approved. XL/2XL: do not use without checking |
| PyTorch / torchvision (code) | BSD-3 | Approved |
| MobileNetV3-Small weights (`IMAGENET1K_V1`) | **UNVERIFIED** | Weights file: `mobilenet_v3_small-047dcff4.pth` from `download.pytorch.org`. The torchvision source tree and README say BSD-3 for code; no separate licence file accompanies the weights download and no model card with an explicit weights-only licence statement was found. **Verify before shipping to customers.** Check `torchvision/models/_api.py` and the accompanying model card page, or email pytorch-license@meta.com. |
| OpenCV | Apache 2.0 | Approved; bundled FFmpeg (see below) is LGPL-2.1 — shipping requires dynamic linking, which the wheel already provides. Do not statically link. |
| OpenCV bundled FFmpeg (`opencv_videoio_ffmpeg510_64.dll`) | **LGPL-2.1** | **Confirmed Dec 1 2026** from `cv2/LICENSE-3RD-PARTY.txt` in opencv-python 5.1.0.95. FFmpeg 5.1, avcodec 63.1.102. LGPL-2.1 permits closed-source products **provided**: (a) FFmpeg is dynamically linked (the wheel DLL satisfies this), (b) users can relink with a modified FFmpeg. Shipping obligation: include the LGPL notice and make the DLL replaceable. Do **not** statically link OpenCV with FFmpeg in any build. |
| supervision | MIT (believed) | **Verify** on the repo (package metadata License field is empty) |
| trackers (ByteTrack) 2.7.0 | Apache 2.0 | Approved (confirmed with `pip show`) |
| scikit-learn 1.9.1 | BSD-3 | Approved. Used for LogisticRegression head + StandardScaler + metrics. |
| joblib 1.6.0 | BSD-3 | Approved. Used to serialise the trained classifier pipeline. |
| pytest | MIT | Dev only |
| Ultralytics YOLO | AGPL-3.0 | **Excluded** |
| Roboflow "Dining table clean / not clean" | CC BY 4.0 | OK with attribution; Phase 2 |
| Roboflow occupied/empty chair sets | Mixed (some CC BY 4.0) | Review each before use |
| Roboflow "Table Status Tracking", "Comptoire / table" | Unknown | Do not use until each page's license is read |

Dataset caveat: a dataset's license covers its labels; its images may come from elsewhere. Review before shipping models trained on them. Datasets are not needed until Phase 2.

---

## 12. Key requirements to keep in mind (from the SRS)

- Seat/leave confirmation times configurable per location (proposed defaults 10 s / 60 s, to be tuned on pilot footage).
- Event types: `table_seated`, `table_vacated`, `table_needs_cleaning`, `table_cleaned`, `table_waiting_long`, `staff_arrived`, `attention_suggested`, `bill_request_suggested`, `camera_offline`, `camera_online`, `device_offline`.
- FR-3.4: no facial recognition or individual identification, in every phase.
- NFR-16: events carry table IDs, counts, states, timestamps only.
- NFR-20: models must be swappable by configuration without code changes in the surrounding pipeline (keep `PersonDetector` behind a small interface).
- NFR-22: automated tests for the state machine, event handling, and APIs.
- ML rules: fine-tune from pretrained weights; split datasets by time or restaurant, not random frames; evaluate on footage from a camera not seen in training; record dataset versions, license review, and accuracy per model release.

---

## 13. Working conventions

- Give complete, runnable code with the file path for each file, plus exactly how to run and test it.
- Build in small pieces; walk through steps one at a time with brief descriptions only (developer is an experienced Django backend developer, new to AI/ML and to Windows-side Python setup).
- Explain ML concepts briefly in plain language the first time they come up.
- Logic code gets pytest tests. Model/video code gets a manual smoke script.
- If unsure about a library's API or version-specific behavior, say so and name what to check instead of guessing. When an error is pasted, diagnose from the actual message.
- State assumptions; ask one question at a time.
- If a plan conflicts with the SRS, the decisions in section 2, or good engineering practice, say so directly with the reason before proceeding.
- Focus on engineering; business, pricing, and strategy are handled elsewhere.
- Keep replies focused, with no long intros or recaps.

---

## 14. Open questions (from the SRS, still unanswered)

1. Which restaurant is the pilot site, and what camera access will it provide?
2. Do staff wear uniforms that can support staff identification?
3. What hardware is available for edge devices (affects NFR-2 benchmarking)?
4. What are the approved accuracy targets for the pilot?
5. Who owns and approves collection, storage, and deletion of training footage?
6. What privacy and signage obligations apply in the deployment country?
7. Which notification channels do staff actually use?
8. Must everything be permissively licensed, or can a commercial license be bought for a restricted component?
