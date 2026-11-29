# Architecture, code layout and project history

Moved here from the old README (29 Nov 2026), with the changes from the original plan added. The
diagrams are in the main [README](../README.md#system-architecture).

## Pipeline in text form

```
RTSP cameras / MediaMTX replaying recorded clips
        │  bursts of 5 consecutive frames, every 2 s
        ▼
app.camera_manager ──► Redis list frame_queue:{zone}      (FRAME_SOURCE=local: read in-process)
        │
        ▼
app.worker — every 2 s, per zone
  ├─ YOLOv8 + CSRNet on the middle frame ──► count, density map ──► persons/m²   (app.calibration)
  ├─ Farneback flow across the burst ──► turbulence 0–1, speed            (ml.optical_flow)
  └─ RiskEngine: pressure = density × (1 + k·turbulence), 30 s mean ──► GREEN … RED
        ├─► ExitRouter: Dijkstra over live pressure ──► best exits, gate actions
        ├─► AlertDispatcher: console / Telegram, cooldown + escalation
        └─► MongoDB Atlas: readings, incidents, alerts (saved in the background; falls back to memory)
        ▼
FastAPI + Socket.IO (app.main) ──► React dashboard (frontend/): Command Centre, alerts, overlays, trend
```

`FRAME_SOURCE=local` (the default, used for the demo) reads the clips inside the backend process. The
Redis and MediaMTX path (`FRAME_SOURCE=redis`, Docker) is built and unit-tested, but has not yet been
run.

## Code layout

| Path | Purpose | Plan section |
|---|---|---|
| `backend/app/csrnet_model.py` | CSRNet and `DensityEstimator` | §4.1 |
| `backend/app/detector.py` | YOLOv8 person detection | — |
| `backend/ml/optical_flow.py` | Burst Farneback flow, `compute_flow`, turbulence score, camera motion, scene cuts | §4.2 |
| `backend/app/risk_engine.py` | Crowd pressure, risk levels, `RiskEngine` (rolling mean) | §4.3–4.4 |
| `backend/app/surge.py` | Optional speed-surge trigger | — |
| `backend/app/calibration.py` | Floor-marker homography → persons/m², 3x3 grid, hotspot | §4.5 |
| `backend/app/pipeline.py` | One zone, one burst → risk status (hybrid count) | Layer 2 |
| `backend/app/camera_manager.py` | Camera reader threads, Redis burst queue, reconnect backoff | Layer 1 |
| `backend/app/exit_router.py`, `gate_actions.py` | Walkway graph, Dijkstra exits; gate actions per level | Layer 3 |
| `backend/app/alert_dispatcher.py` | Alert policy and channels (console, Telegram) | Layer 3, §4.6 |
| `backend/app/worker.py`, `store.py`, `main.py` | Inference loop, storage (MongoDB / memory), API | Layer 4 |
| `backend/app/auth.py`, `reports.py` | Login and roles; report queries | Layer 4 |
| `backend/app/video_analysis.py`, `video_jobs.py`, `video_api.py` | Uploaded videos: live-identical sampling, job queue, video zones, endpoints | Layer 4 |
| `backend/app/tiled_inference.py` | Tiled / upscaled inference (evaluated, not wired into the live pipeline) | — |
| `backend/ml/` | Density maps, dataset preparation, training, evaluation, Grad-CAM, annotations, India dataset steps | §5, §8 |
| `backend/ml/gradcam.py` | Grad-CAM for CSRNet, hand-written (the pytorch-grad-cam package breaks the annotator's OpenCV) | Layer 4 |
| `backend/tools/` | Command-line tools: frames, annotator, CVAT import, users, alert test, offline video analysis, zone calibration, weights | Phase 1 |
| `backend/tests/` | pytest suite | — |
| `frontend/src/cc/` | Command Centre (the main dashboard) | Layer 4 |
| `frontend/src/components/` | Classic dashboard, login, video analysis, reports | Layer 4 |
| `frontend/src/api.js`, `useLiveZones.js` | All network I/O: REST client, Socket.IO, image feed | Layer 4 |
| `frontend/src/risk.js`, `liveState.js`, `sound.js` | Risk colours/labels, sort order, 10 s stale rule; live-state reducer; alert sounds | Layer 4 |
| `config/zones.json`, `site_map.json` | Cameras, ROIs, areas / calibration; schematic map positions | — |
| `scripts/` | Demo start/stop, training launchers, benchmarks and evaluation scripts | §8 |
| `results/` | Measured tables and figures for the thesis; see [results/README.md](../results/README.md) | §8 |

## Changes from the original plan

The plan is `Nashik_Kumbh_Mela_2027_Implementation_Plan_v2.docx` (kept outside the repository).

| Plan | What was built | Why / note |
|---|---|---|
| PostgreSQL + PostGIS + Alembic | MongoDB Atlas (`backend/app/store.py`), with in-memory fallback | Changed on 2026-10-08 |
| Twilio SMS alerts | Console and Telegram only; `sms` is rejected | India's DLT registration blocks or delays unregistered SMS |
| React + Leaflet with a GeoJSON floor plan | SVG schematic map, "not to scale" (`frontend/src/cc/GhatMap.jsx`) | No surveyed site map yet |
| pytorch-grad-cam | Grad-CAM written with torch hooks (`backend/ml/gradcam.py`) | The package breaks the GUI OpenCV the annotator needs |
| "Turbulence = variance of flow directions" | `1 − \|mean v\|² / mean \|v\|²` per block | Angles wrap at ±180° |
| "pressure = density × velocity variance (Helbing's formula)" | `density × (1 + 0.5 × turbulence)`, *inspired by* Helbing | Not Helbing's formula |
| UCF-QNRF for dense scenes | JHU-CROWD++ (fine-tune run on 2 Nov 2026) | QNRF not downloaded |
| CSRNet only | YOLOv8s + CSRNet hybrid count | YOLO is better in sparse scenes |
| Green / Yellow / Red (proposal) | Green / Yellow / Orange / Red | Earlier warning before Red |
| Render / Vercel deployment, full Docker Compose test, v1.0 tag, notebooks | Not done | See the README roadmap |

## Original phase plan (historical)

The phase table from the old README, with the status corrected on 29 Nov 2026 from
[results/project_status.md](../results/project_status.md).

| Phase | Month | What it builds | Status on 29 Nov 2026 |
|---|---|---|---|
| 1 Foundation | Oct 2026 | Frame extraction, head-point annotator, CVAT import, density maps, infra, alert test | Code done. No Indian videos collected or annotated. Docker not run |
| 2 AI model | Nov 2026 | CSRNet training/evaluation, optical flow, risk engine, calibration | Code done. Own Part A training ended at val MAE 144.4. JHU fine-tune done (not yet evaluated on Part A / Kumbh). No zone calibrated |
| 3 Backend | Dec 2026 | FastAPI + Socket.IO, inference worker, exit router, Telegram alerts, MongoDB Atlas storage, Docker | Done, apart from Docker (built, not run) |
| 4 Dashboard | Jan 2027 | React dashboard: live zone cards, alerts + RED banner, snapshot with density/Grad-CAM overlays, pressure chart, login, reports | Done; checked in a headless browser on 9 Oct 2026 |
| 5 Evaluation | Feb 2027 | Flow benchmark, stress test, public weights, Kumbh check, UMN, India fine-tuning | Partly done: flow, stress test (old settings), Part A (public weights), Kumbh 14 frames, UMN. India fine-tuning, alert latency and false-alarm rate not started |
| 6 Thesis | Mar 2027 | Campus calibration test, demo video, thesis | Not started |
