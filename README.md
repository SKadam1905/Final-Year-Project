# Real-Time Crowd Density Estimation and Stampede Risk Prediction for Nashik Kumbh Mela 2027

A final-year project prototype that estimates crowd density from recorded crowd video, turns it into
four stampede-risk levels, and gives alerts, exit-route advice and a live dashboard for security staff.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics%208.4-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.142-009688?logo=fastapi&logoColor=white)
![Socket.IO](https://img.shields.io/badge/Socket.IO-4-010101?logo=socketdotio&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-3.4-06B6D4?logo=tailwindcss&logoColor=white)
![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)

> **Prototype on recorded footage.** The demo cameras are 2025 Prayagraj Maha Kumbh news clips that
> stand in for Nashik cameras. Zone areas are estimates, not measurements, so the densities and risk
> levels shown are illustrative. Live use would need police / Mela-authority CCTV access and per-camera
> calibration.

## Contents

- [Problem statement and objectives](#problem-statement-and-objectives)
- [Features](#features)
- [System architecture](#system-architecture)
- [Workflow](#workflow)
- [Alert sequence](#alert-sequence)
- [Risk levels](#risk-levels)
- [Tech stack](#tech-stack)
- [Folder structure](#folder-structure)
- [Quick start (Windows)](#quick-start-windows)
- [Using the dashboard](#using-the-dashboard)
- [Models, datasets and licences](#models-datasets-and-licences)
- [Results](#results)
- [Limitations](#limitations)
- [Roadmap and remaining work](#roadmap-and-remaining-work)
- [Team](#team)
- [References](#references)

Detailed guides are in [docs/](docs/README.md).

## Problem statement and objectives

Millions of pilgrims gather in the confined ghats of the Kumbh Mela over a few days, and crowd density
can rise within minutes. CCTV cameras are already in place, but watching many feeds at once is limited
by human attention, fatigue and reaction time. Dangerous congestion is often noticed only once it is
already hazardous.

This project turns video into automatic density estimates, risk levels, alerts and route advice, so
that security staff can act earlier. The decisions stay with the staff.

The five objectives of the approved proposal:

1. Estimate crowd density with AI from recorded or dataset videos that simulate live CCTV.
2. Classify crowd conditions into stampede-risk levels.
3. Generate timely alerts and safe-route recommendations for security personnel.
4. Provide a central dashboard for density, risk, alerts and recommendations.
5. Keep density records and alert history for analysis and reporting.

## Features

**Working** = built, tested, and checked on the recorded clips or in a browser.
**Built, not validated** = code and tests exist, but it is not yet proven on real data.
**Planned** = not built yet.

| Feature | Status | Notes |
|---|---|---|
| Recorded clips as camera zones; one burst of 5 frames every 2 s per zone | Working | `backend/app/worker.py`; run on the 3 demo clips |
| Hybrid count: YOLOv8s person detection in sparse scenes, CSRNet density map otherwise | Working | Accuracy is weak on aerial and dense views (see [Results](#results)) |
| Optical-flow turbulence | Working | It did **not** meet its validation target on UMN (see [Results](#results)) |
| Video analysis page: upload a video, get a report or loop it as a test camera | Working | `backend/app/video_analysis.py`, `frontend/src/components/VideoPage.jsx` |
| Command Centre dashboard: KPI strip, schematic ghat map, live panels, alert feed | Working | `frontend/src/cc/`; checked in a headless browser |
| Density heatmap, YOLO boxes and Grad-CAM overlays | Working | `backend/ml/gradcam.py`, `backend/app/visualize.py` |
| Alert sounds: double beep for ORANGE; for RED a banner and a siren that repeats every 30 s until acknowledged | Working | `frontend/src/sound.js` |
| Login with two roles (admin, officer) | Working | `backend/app/auth.py`; PBKDF2 password hashes |
| Logging to MongoDB Atlas, with an in-memory fallback | Working | `backend/app/store.py` |
| Reports: alert and incident history, per-zone summary, CSV export, print | Working | `backend/app/reports.py` |
| Weights provenance check: demo or unknown weights are refused | Working | `backend/app/csrnet_model.py` |
| Alerts to console and Telegram, with a 10-minute cooldown and an escalation bypass | Built, not validated | Tested with a mocked connection. No saved record of a real Telegram delivery or its delay |
| Risk levels from crowd pressure and a 30 s average | Built, not validated | Unit-tested. Thresholds not checked on calibrated footage; false-alarm rate not measured |
| Persons/m², 3x3 grid and hotspot | Built, not validated | Zone areas are estimates |
| Zone calibration from a measured rectangle (homography) | Built, not validated | `backend/tools/calibrate_zone.py`; no zone is calibrated yet |
| Exit routes (Dijkstra) and gate actions per level | Built, not validated | The 11-node walkway graph is a schematic placeholder |
| Scene-cut and camera-motion handling | Built, not validated | Checked on synthetic scenes and unit tests only |
| Speed-surge trigger | Built, not validated | **Off by default** (`SURGE_TRIGGER=0`); tested on UMN only |
| RTSP cameras through MediaMTX and Redis (Docker) | Built, not validated | Unit-tested with a fake Redis; Docker not yet run |
| CSRNet fine-tuned on JHU-CROWD++ | Built, not validated | Evaluated on JHU only; **not yet evaluated on Part A or the Kumbh frames**; not used live |
| India dataset tools (frames, crops, pre-annotation, CVAT import, split by location) | Built, not validated | No Indian videos collected yet |
| CSRNet fine-tuned on Indian festival footage | Planned | |
| Measured alert delay and false-alarm rate; campus calibration test | Planned | |
| Cloud deployment (API and dashboard) | Planned (optional) | |

SMS alerts through Twilio were **removed**. India's DLT registration blocks or delays unregistered SMS,
so alerts go to the console and Telegram only.

## System architecture

```mermaid
flowchart LR
    subgraph IN["Video input"]
        CLIPS["Recorded clips<br/>data/india_dataset/raw_videos"]
        RTSP["RTSP streams via MediaMTX<br/>(Docker, not yet run)"]
        UP["Uploaded videos<br/>(Video analysis page)"]
    end
    subgraph SRC["Frame source"]
        LOCAL["FRAME_SOURCE=local<br/>read inside the backend"]
        REDIS["FRAME_SOURCE=redis<br/>camera_manager + Redis"]
    end
    subgraph BE["Backend: FastAPI + Socket.IO"]
        WORKER["Inference worker<br/>every 2 s per zone"]
        ANALYSE["Zone analyser<br/>YOLOv8s + CSRNet,<br/>optical flow, grid"]
        RISK["Risk engine<br/>pressure, 30 s mean, level"]
        ROUTE["Exit router<br/>Dijkstra + gate actions"]
        ALERT["Alert dispatcher<br/>cooldown, escalation"]
        VIDEO["Video jobs<br/>same pipeline, offline"]
        API["REST API + Socket.IO<br/>login, reports"]
    end
    subgraph OUT["Outputs"]
        DB[("MongoDB Atlas<br/>or in-memory store")]
        TG["Console / Telegram"]
        UI["React dashboard<br/>Command Centre"]
    end
    CLIPS --> LOCAL
    RTSP --> REDIS
    UP --> VIDEO
    LOCAL --> WORKER
    REDIS --> WORKER
    WORKER --> ANALYSE --> RISK
    VIDEO --> ANALYSE
    RISK --> ROUTE
    RISK --> ALERT
    ALERT --> TG
    WORKER --> DB
    ALERT --> DB
    WORKER --> API
    DB --> API
    API <--> UI
```

More detail, including the code layout and the changes from the original plan, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Workflow

What happens to each camera zone every 2 seconds:

```mermaid
flowchart TD
    A["Video: recorded clip, RTSP stream or upload"] --> B["Burst of 5 consecutive frames every 2 s"]
    B --> C{"Scene cut inside the burst?"}
    C -->|yes| X["Skip this reading"]
    C -->|no| D["Middle frame"]
    C -->|no| E["All 5 frames"]
    D --> F["YOLOv8s person detection"]
    D --> G["CSRNet density map"]
    F --> H{"YOLO and CSRNet both count fewer than 60?"}
    G --> H
    H -->|yes| I["Count from YOLO"]
    H -->|no| J["Count from CSRNet"]
    I --> K["Density = count / zone area<br/>persons per m², 3x3 grid, hotspot"]
    J --> K
    E --> L["Farneback optical flow<br/>camera motion removed"]
    L --> M["Turbulence 0 to 1, mean speed"]
    K --> N["Pressure = density × (1 + 0.5 × turbulence)"]
    M --> N
    N --> O["Mean of the last 15 readings (30 s)"]
    O --> P{"Risk level<br/>GREEN / YELLOW / ORANGE / RED"}
    M -.->|"speed surge (off by default)"| P
    P --> Q["Dashboard: zone status, map, charts"]
    P --> R["Exit route (Dijkstra) and gate actions"]
    P -->|ORANGE or RED| S["Alert: console / Telegram"]
    R --> Q
    R --> S
```

## Alert sequence

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Camera or clip
    participant W as Inference worker
    participant R as Risk engine
    participant P as Alert policy
    participant T as Console / Telegram
    participant DB as MongoDB Atlas
    participant API as FastAPI + Socket.IO
    participant UI as Dashboard
    actor O as Security officer
    loop Every 2 s, for each zone
        Cam->>W: Burst of 5 frames
        W->>R: Density and turbulence
        R-->>W: 30 s mean pressure and risk level
        W->>DB: Save reading (background queue)
        W->>P: Should this zone alert now?
        alt ORANGE or RED, and first alert, a higher level, or cooldown over
            P->>T: Message with hotspot, exit route and gate actions
            T-->>P: Delivered or failed, with latency_ms
            W->>DB: Save alert and its deliveries
            W->>API: density_update and alert events
            API-)UI: Socket.IO density_update and alert
            UI->>O: Banner and sound (RED siren repeats every 30 s)
            O->>UI: Acknowledge
            UI->>API: POST /api/alerts/{id}/ack
            API->>DB: Store who acknowledged, and when
            API-)UI: Socket.IO alert_ack
        else GREEN or YELLOW, or within the 10-minute cooldown
            W->>API: density_update event
            API-)UI: Socket.IO density_update
        end
    end
```

The message is sent inside the zone's processing step, so a slow Telegram send delays that zone's
update (connect timeout 3 s, read timeout 5 s).

## Risk levels

```
pressure = density × (1 + k × turbulence)        k = 0.5
```

- **density:** persons per m². The zone's count divided by its ground area: the zone's `area_m2`
  estimate, or a calibrated area once the zone has one.
- **turbulence:** 0 for an orderly stream, near 1 for counter-flow. Computed from optical flow as
  `1 − |mean v|² / mean |v|²` per 32×32 block.
- The formula is *inspired by* Helbing et al. (2007); it is not their crowd-pressure formula.

The risk level comes from the **mean of the last 15 readings within 30 s** (one reading every 2 s).

| Level | Smoothed pressure | Action |
|---|---|---|
| GREEN | below 2.0 | Dashboard only. Normal operation. |
| YELLOW | 2.0 to below 4.0 | Dashboard warning. Monitor the crowd at the hotspot; prepare marshals at the feeding gates. |
| ORANGE | 4.0 to below 6.0 | Alert (console / Telegram) with the exit route. Hold inflow at the nearest feeding gate; open the best other exit. |
| RED | 6.0 and above | The same alert, plus a full-width dashboard banner and a repeating siren. Stop inflow at all feeding gates; open all exits; announce the route out. |

**When alerts are sent:**

- Only for ORANGE and RED.
- At most one alert per zone per 10 minutes.
- A rise in level (such as ORANGE → RED) always alerts at once.

Thresholds, k and the cooldown are settings (`RISK_YELLOW`, `RISK_ORANGE`, `RISK_RED`, `PRESSURE_K`,
`ALERT_COOLDOWN_S`).

**Effect of the 30-second average.** It stops one-off spikes from raising alarms, but it also delays
alerts. Calculated by feeding the real `RiskEngine` synthetic pressure steps from a baseline of 1.0
([results/project_status.md](results/project_status.md), section 6.2; calculated from the code, not
measured on video):

| Pressure jumps to | Time until the level shows |
|---|---|
| 4.2 (ORANGE) | 28 s |
| 6.2 (RED) | 28 s |
| 9.0 (RED) | 18 s |
| 20.0 (RED) | 6 s |

A 10-second spike to pressure 7 only reaches YELLOW. The optional speed-surge trigger exists for fast
changes like this, but it is off by default. See [docs/METHOD_NOTES.md](docs/METHOD_NOTES.md).

## Tech stack

Versions are those installed in the project's environment (`backend/requirements.lock.txt`,
`frontend/package.json`).

| Layer | Technology |
|---|---|
| Crowd counting | PyTorch 2.14.1 (CUDA 12.6), torchvision 0.29.1; CSRNet (VGG-16 front end, dilated back end); YOLOv8s via Ultralytics 8.4.174 |
| Motion and images | OpenCV 5.0 (Farneback optical flow), NumPy 2.4, SciPy 1.17 |
| Routing | NetworkX 3.6 (Dijkstra) |
| Backend | Python 3.11, FastAPI 0.142, Uvicorn 0.54, python-socketio 5.17, httpx 0.28 (Telegram Bot API) |
| Storage | MongoDB Atlas via PyMongo 4.18 (in-memory fallback); Redis 7.2 frame queue (optional, Docker) |
| Dashboard | React 19.3, Vite 8.3, Tailwind CSS 3.4.19, Recharts 3.10, socket.io-client 4.8 |
| Testing | pytest 9.1, mongomock, fakeredis; Vitest 5.0, Testing Library, jsdom |
| Streaming (optional) | MediaMTX + FFmpeg (`docker-compose.yml`) |
| Hardware used | One laptop: NVIDIA GeForce RTX 2050 (4 GB), 7.6 GB RAM, Windows 11 |

## Folder structure

```
nashik-kumbh-stampede-predictor/
├── backend/
│   ├── app/          FastAPI app, inference worker, risk engine, alerts, exit router, storage, login
│   ├── ml/           CSRNet training and evaluation, optical flow, Grad-CAM, dataset preparation
│   ├── tools/        command-line tools: users, annotation, calibration, weights, video analysis
│   └── tests/        pytest suite
├── frontend/
│   └── src/          React dashboard: cc/ (Command Centre), components/ (classic view, video, reports)
├── config/           zones.json (cameras, areas), site_map.json (schematic map)
├── data/             datasets, videos and uploads (git-ignored, except README.md and sources.csv)
├── docs/             detailed guides
├── results/          measured tables and figures, with the scripts that made them
├── scripts/          demo start/stop, training launchers, benchmarks, evaluation scripts
├── thesis/           thesis chapters and figures (empty so far)
├── notebooks/        (empty so far)
├── docker-compose.yml, mediamtx.yml
└── .env.example      every setting, with its default
```

## Quick start (Windows)

Full instructions: [docs/SETUP.md](docs/SETUP.md). A full install on a fresh machine has not yet been
verified.

**Prerequisites:** Windows 10/11, Python 3.11, Git, Node.js 22.13 or newer. An NVIDIA GPU is optional
(CPU works, slowly), and a free MongoDB Atlas cluster is optional (without it, data is kept in memory).

**Install** (from the repository root):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r backend\requirements-dev.txt
copy .env.example .env
cd frontend; npm install; cd ..
```

**Model weights** are not in git:

1. Download the CSRNet authors' Part A checkpoint (linked from
   https://github.com/leeyeehoo/CSRNet-pytorch) into `backend\ml\weights\public\`.
2. Import it and fetch YOLOv8s:

   ```powershell
   cd backend
   ..\venv\Scripts\python.exe -m tools.import_public_weights ml\weights\public\PartAmodel_best.pth.tar ml\weights\public\csrnet_partA_public.pth
   ..\venv\Scripts\python.exe -m tools.get_yolo_weights yolov8s
   ..\venv\Scripts\python.exe -m tools.create_user admin1 --role admin --name "Control Room"   # asks for a password
   cd ..
   ```

3. In `.env`, set `CSRNET_WEIGHTS=backend/ml/weights/public/csrnet_partA_public.pth`.

**Environment variables** (names only; [`.env.example`](.env.example) explains each, and
[docs/SETUP.md](docs/SETUP.md#environment-variables) lists them all):

| Purpose | Variables |
|---|---|
| Model and frames | `CSRNET_WEIGHTS`, `YOLO_WEIGHTS`, `DEVICE`, `INFER_MAX_WIDTH`, `FRAME_SOURCE`, `ZONES_CONFIG` |
| Risk | `PRESSURE_K`, `RISK_YELLOW`, `RISK_ORANGE`, `RISK_RED`, `ROLLING_WINDOW_S`, `ROLLING_MAXLEN` |
| Alerts | `ALERT_CHANNEL`, `ALERT_COOLDOWN_S`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |
| Storage | `MONGODB_URI`, `MONGODB_DB` |
| Login | `SECRET_KEY`, `USERS_CONFIG`, `SESSION_HOURS` |

Never commit `.env`.

**Run** (starts the backend and the dashboard in the background, then prints the URL,
http://localhost:5173):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1 -ConsoleAlerts   # no Telegram messages
```

**Stop:**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_demo.ps1
```

**Test:**

```powershell
cd backend; ..\venv\Scripts\python.exe -m pytest; cd ..
cd frontend; npm test; cd ..
```

On a laptop with little memory, use `scripts\test_low_memory.ps1` instead of a single pytest run (see
[docs/SETUP.md](docs/SETUP.md#testing)). The tests use fake alert channels and in-memory databases, so
they never send real alerts.

## Using the dashboard

Log in at http://localhost:5173. Accounts are created with `python -m tools.create_user` (see
[docs/USER_GUIDE.md](docs/USER_GUIDE.md#accounts-and-roles)).

| Role | Can use |
|---|---|
| **admin** (Control Room Admin) | Command Centre, acknowledge alerts, Video analysis, Reports, classic view |
| **officer** (Security Officer) | Command Centre, acknowledge alerts, classic view |

| Page | Address | What it shows |
|---|---|---|
| Command Centre | `#/` | KPI strip, schematic ghat map coloured by risk, live camera with overlays, trend chart, safest exit, gate actions, alert feed with Acknowledge |
| Video analysis | `#/video` | Upload a video; analyse it once, or loop it as a test camera |
| Reports | `#/reports` | Alert and incident history, per-zone summary, CSV export, print |
| Classic view | `#/classic` | The first dashboard: zone cards sorted by risk, zone details, alerts |

The full walkthrough and a 3-minute viva demo script are in
[docs/USER_GUIDE.md](docs/USER_GUIDE.md).

**Screenshots.** Only the login page is shown here. The other screenshots contain frames of news
footage, so they are kept out of the repository.

| Desktop | Phone |
|---|---|
| ![Login page, desktop](results/ui/p6_login_desktop.png) | ![Login page, phone](results/ui/p6_login_phone.png) |

## Models, datasets and licences

| Model | Role | Status |
|---|---|---|
| CSRNet, the authors' public ShanghaiTech Part A weights | Density map, dense scenes | **The live model.** Not trained by us |
| YOLOv8s, COCO-pretrained, person class | Person detection, sparse scenes | Live |
| CSRNet trained here on Part A | — | Not used: validation MAE 144.4 |
| CSRNet fine-tuned here on JHU-CROWD++ | — | Not used yet: not evaluated on Part A or the Kumbh frames |

| Dataset | Used for | Licence / terms |
|---|---|---|
| ShanghaiTech Part A | Training and the Part A test | Academic use per the project plan; the dataset's own terms are not yet verified here |
| JHU-CROWD++ | Fine-tuning and its evaluation | Academic and non-commercial use only ([results/PUBLIC_DATASETS.md](results/PUBLIC_DATASETS.md)) |
| UMN Unusual Crowd Activity | Turbulence and speed-surge validation | Not yet verified |
| Kumbh news clips (News9, PTI) | Demo cameras; 14 hand-counted evaluation frames | Third-party footage: not redistributed, kept out of git |

The ultralytics package is AGPL-3.0 (from its package metadata). The licence of the CSRNet public
weights is not yet verified. This repository has no licence file yet. Details, provenance and training
commands: [docs/MODELS_AND_DATA.md](docs/MODELS_AND_DATA.md).

## Results

Measured values only. "Synthetic" means a generated test clip, not real footage. More detail:
[results/README.md](results/README.md) and [results/project_status.md](results/project_status.md).

| What was measured | Result | Test conditions | Source |
|---|---|---|---|
| Counting on ShanghaiTech Part A (live model) | MAE **71.8**, RMSE **120.2** (paper: 68.2 / 115.0) | 182 test images, public weights, evaluated once | [results/public_pretrained/csrnet_summary.md](results/public_pretrained/csrnet_summary.md) |
| Our own CSRNet trained on Part A | Best validation MAE **144.4** | 30 validation images; stopped early at epoch 134 (best at 94) | [results/train_log.csv](results/train_log.csv) |
| JHU-CROWD++ fine-tune | Test MAE **97.2** / RMSE 337.2, against 116.8 / 481.3 for the starting public weights | 1,600 test images limited to 1024 px; not comparable with full-resolution papers | [results/public_finetune/final_eval.csv](results/public_finetune/final_eval.csv) |
| Counting on Kumbh news frames (hybrid count) | Relative error **45.3%** overall: aerial 89.3%, close 29.2%, medium 23.3%, wide 15.1%. CSRNet alone 56.8%, YOLO alone 74.1% | 14 frames, 640x360, 424.5 heads in all; the counting regions are small and the densest frame was left out; two annotators differ by 23.3% on average | [results/kumbh_eval_baseline.md](results/kumbh_eval_baseline.md) |
| Tiled / upscaled inference on the same frames | Best variant 44.4% (hybrid 1x + sliced YOLO); upscaling made close-ups worse | Same 14 frames | [results/kumbh_eval_tiling.md](results/kumbh_eval_tiling.md) |
| Model speed | YOLOv8s 19.3 ms, CSRNet 102.1 ms per frame (median) | 40 frames from each of the 3 demo clips (640x360), RTX 2050; YOLO in half precision, CSRNet with mixed precision | [results/yolo_benchmark.md](results/yolo_benchmark.md) |
| Optical flow at 320 px | 50.4 ms per burst; 18.2× faster than full 1280 px; r = 0.998 against full resolution | Synthetic clip, 133 bursts | [results/flow_speed_vs_accuracy.md](results/flow_speed_vs_accuracy.md) |
| Cameras per 2 s cycle | 2 cameras with CSRNet at 1280 px; 4 cameras at 960 px (mean 1.07 s, p95 1.19 s); 8 cameras miss the cycle in every setting | Synthetic clip, untrained weights, before YOLO was added | [results/stress_test.md](results/stress_test.md) |
| Turbulence as a panic detector | AUC **0.594** (plan target: above 0.80); about chance (0.515) once time in the clip is controlled for | UMN, 11 clips | [results/umn_validation.md](results/umn_validation.md), [results/umn_speed_surge.md](results/umn_speed_surge.md) |
| Speed surge as a panic detector | 9 of 11 panics caught, 0.71 false alarms per minute of normal walking | UMN, two readings in a row, leave-one-scene-out | [results/umn_speed_surge.md](results/umn_speed_surge.md) |
| Ground-truth density maps | Worst gap between a map's sum and its head count: 2.7e-07% | ShanghaiTech Part A and B | [results/density_map_check.md](results/density_map_check.md) |
| Automated tests | 426 backend passed, 1 skipped, 0 failed; 107 dashboard passed | Run on 29 Nov 2026 | [results/project_status.md](results/project_status.md) |

Not yet measured: alert delivery time, the delay of the 30 s average on real video, the false-alarm
rate on normal footage, and counting accuracy after Indian fine-tuning.

## Limitations

- **Prototype on recorded footage.** The cameras are replayed news clips from Prayagraj (2025), not
  Nashik CCTV. Nothing has been tested on a live camera feed.
- **Counting accuracy on Kumbh footage is weak**, especially for aerial and dense views. The live model
  is the CSRNet authors' public model; no model has been adapted to Indian footage yet.
- **Density and risk levels are illustrative.** Zone areas are visual estimates and no camera is
  calibrated, so persons/m² and the GREEN-to-RED levels are not real measurements. In the demo, the
  RED level comes from a test video given a small area.
- **Turbulence did not meet its target** on UMN. The speed-surge trigger did better there, but it is off
  by default and untested on dense crowds.
- **Alerts are delayed by the 30 s average** (up to about 28 s, see [Risk levels](#risk-levels)), and
  short surges can be hidden. Delivery time and the false-alarm rate have not been measured.
- **The exit graph is a schematic placeholder,** with 11 nodes and estimated distances, not a surveyed
  Ramkund map.
- **One laptop GPU (4 GB).** Only 2–4 cameras fit the 2 s cycle, depending on settings.
- **Not run:** the Docker / MediaMTX / Redis path, cloud deployment, and the India fine-tuning.
- **Privacy:** the system stores counts and densities, not identities, but any live deployment would
  fall under India's DPDP Act 2023 and need a Data Protection Impact Assessment and Mela-authority
  approval.

## Roadmap and remaining work

From [results/project_status.md](results/project_status.md), in priority order:

**Must do**

- [ ] Evaluate the JHU fine-tuned model on the Part A test set and the 14 Kumbh frames; choose the live weights
- [ ] Commit the fine-tuning results and write them up
- [ ] Measure alert timing: the 30 s average delay on video, and Telegram delivery time
- [ ] Calibrate at least one zone and check it against a group of known size
- [ ] Measure the false-alarm rate on at least 30 minutes of normal crowd footage
- [ ] Re-run the stress test with the current settings (YOLO on, real clips)
- [ ] Collect and annotate Indian festival footage; fine-tune and report before / after
- [ ] Write the thesis and record the 90-second demo video

**Should do**

- [ ] Decide on the speed-surge trigger after testing it on dense footage
- [ ] Send Telegram alerts outside the inference loop
- [ ] Replace the schematic exit graph with real walkways
- [ ] Run the Docker stack once, or drop it from the claims

**Optional**

- [ ] Cloud deployment of the API and dashboard
- [ ] IEEE paper
- [ ] Add a licence file

## Team

**Group 27**, Department of Information Technology, Sanjivani College of Engineering, Kopargaon.
Academic year 2026–27.

| Team | Guide |
|---|---|
| Shubham Kadam · Rohit Kokare · Shraddha Deokar · Mitali Mishra | Mr. A. S. Dalvi |

## References

1. Y. Li, X. Zhang, D. Chen, "CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes," *CVPR*, 2018.
2. Y. Zhang, D. Zhou, S. Chen, S. Gao, Y. Ma, "Single-Image Crowd Counting via Multi-Column Convolutional Neural Network," *CVPR*, 2016 (ShanghaiTech dataset).
3. V. A. Sindagi, R. Yasarla, V. M. Patel, "JHU-CROWD++: Large-Scale Crowd Counting Dataset and A Benchmark Method," Technical Report, 2020.
4. G. Jocher et al., *Ultralytics YOLOv8*, 2023.
5. D. Helbing, A. Johansson, H. Z. Al-Abideen, "Dynamics of crowd disasters: An empirical study," *Physical Review E*, 75, 046109, 2007.
6. G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion," *SCIA*, 2003.
7. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
8. Unusual Crowd Activity Dataset, University of Minnesota, http://mha.cs.umn.edu/proj_events.shtml.
9. H. Idrees et al., "Composition Loss for Counting, Density Map Estimation and Localization in Dense Crowds," *ECCV*, 2018 (UCF-QNRF dataset; planned, not used).
10. J. J. Fruin, *Pedestrian Planning and Design*, 1971.
11. The Digital Personal Data Protection Act, 2023 (India).
