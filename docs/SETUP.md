# Setup, running and testing

Detailed instructions moved here from the old README (29 Nov 2026). Commands are for Windows
PowerShell and were checked against the scripts and command-line options in the code. A full install
on a fresh machine has **not yet been verified**.

Contents: [Prerequisites](#prerequisites) · [Install](#install) ·
[Environment variables](#environment-variables) · [Running the system](#running-the-system) ·
[Dashboard (frontend)](#dashboard-frontend) · [RTSP test streams](#rtsp-test-streams-mediamtx) ·
[Alert channels](#alert-channels) · [Database](#database-mongodb-atlas) · [Testing](#testing)

## Prerequisites

- Windows 10/11, Python 3.11, Git
- Node.js 22.13 or newer, for the dashboard (Vite 8, Vitest 5)
- NVIDIA GPU with a recent driver (optional; CPU works, slowly)
- A free MongoDB Atlas cluster for storage (optional: without it, data is kept in memory); see
  [Database](#database-mongodb-atlas)
- Docker Desktop for Redis and MediaMTX (optional). It needs WSL 2 (`wsl --install` in an
  administrator PowerShell) and CPU virtualisation enabled in the BIOS. Until then, use the
  no-Docker mode below. The Docker path has **not yet been verified** on the project laptop.

## Install

```powershell
cd "D:\Final Year Claude\nashik-kumbh-stampede-predictor"
python -m venv venv
venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # CUDA build, ~2.6 GB
pip install -r backend\requirements-dev.txt
copy .env.example .env

cd backend
python -m pytest                  # see Testing below on a low-memory laptop
```

Always run Python with the venv active. The global Python lacks packages such as `pymongo` and
`fakeredis`. Unless a section says otherwise, the commands below run from `backend\`.

`backend\requirements.txt` notes that ultralytics (YOLOv8) must be installed so that it keeps the CUDA
build of PyTorch. The exact versions that passed the test suite on 2026-10-09 are pinned in
`backend\requirements.lock.txt`. Its header gives this command:

```powershell
pip install -r backend\requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

**Model weights are not in git.** `.env.example` points `CSRNET_WEIGHTS` at
`backend/ml/weights/csrnet_best.pth`, which does not exist. To use the model the project runs with,
download the CSRNet authors' Part A checkpoint (linked from https://github.com/leeyeehoo/CSRNet-pytorch),
put it in `backend\ml\weights\public\`, and import it:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.import_public_weights ml\weights\public\PartAmodel_best.pth.tar ml\weights\public\csrnet_partA_public.pth
..\venv\Scripts\python.exe -m tools.get_yolo_weights yolov8s     # YOLOv8s person detector
```

Then set `CSRNET_WEIGHTS=backend/ml/weights/public/csrnet_partA_public.pth` in `.env`.

## Environment variables

Settings are read from `.env` in the repository root (`backend/app/config.py`). Every setting has a
default, and [`../.env.example`](../.env.example) documents each one. Never commit `.env`. Names
only:

| Group | Variables |
|---|---|
| Storage | `MONGODB_URI` (also `MONGO_URI`), `MONGODB_DB`, `REDIS_URL` |
| Frames and zones | `FRAME_SOURCE` (`local` or `redis`), `ZONES_CONFIG`, `SITE_MAP` |
| Model | `CSRNET_WEIGHTS` (also `MODEL_PATH`), `CSRNET_ALLOW_PICKLE`, `DEVICE`, `INFER_MAX_WIDTH`, `FLOW_MAX_WIDTH`, `TURBULENCE_WEIGHTING`, `DEMO_MODE` |
| Detection and hybrid count | `YOLO_WEIGHTS`, `YOLO_IMGSZ`, `YOLO_CONF`, `HYBRID_THRESHOLD`, `HYBRID_RULE`, `GRID_ROWS`, `GRID_COLS` |
| Pipeline and risk | `BURST_SIZE`, `BURST_INTERVAL_S`, `ROLLING_WINDOW_S`, `ROLLING_MAXLEN`, `PRESSURE_K`, `RISK_YELLOW`, `RISK_ORANGE`, `RISK_RED` |
| Speed-surge trigger | `SURGE_TRIGGER`, `SURGE_RATIO`, `SURGE_CONSECUTIVE`, `SURGE_HISTORY_S`, `SURGE_MIN_LEVEL` |
| Alerts | `ALERT_CHANNEL`, `ALERT_COOLDOWN_S`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |
| Login | `SECRET_KEY`, `USERS_CONFIG`, `SESSION_HOURS` |
| API and uploads | `CORS_ORIGINS`, `UPLOAD_DIR`, `VIDEO_MAX_MB` |
| Dashboard (`frontend\.env`) | `VITE_API_URL` |

In PowerShell, `$env:X = ""` deletes the variable, and `.env` then fills it in again. To force a
setting to empty for one run (for example in-memory storage), set it to a space: `$env:MONGODB_URI = " "`.

## Running the system

**Demo in one command (no Docker).** From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1                 # alerts as set in .env
powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1 -ConsoleAlerts  # no Telegram messages
powershell -ExecutionPolicy Bypass -File scripts\stop_demo.ps1
```

It starts the backend and the dashboard hidden in the background (logs in `results\demo_*.log`),
waits until the model is loaded, and prints the URL (http://localhost:5173).

- `-InMemory` keeps the run out of MongoDB.
- If another program holds port 8000 or 5173, it asks before stopping it, or prints the command to do
  it. With `-Force` it stops it without asking.
- It warns about missing `.env` values (weights, Telegram). When MongoDB or Telegram cannot be
  reached, it says so, and the demo still runs with in-memory storage and alerts marked as not
  delivered.
- `stop_demo.ps1` also stops this project's backend or dashboard if they were started by hand on those
  ports.

**A. Without Docker, by hand.** `FRAME_SOURCE=local` is the default: the backend reads the cameras and
video files itself.

- Point `CSRNET_WEIGHTS` at a model. For the authors' original checkpoint, also set
  `CSRNET_ALLOW_PICKLE=true`.
- Put clips in `data\india_dataset\raw_videos\`. Each `rtsp://localhost:8554/<name>` source in
  `config\zones.json` is then read straight from `<name>.mp4` (or .avi/.mov/.mkv).
- A missing clip or an unreachable frame source is logged once, not once per zone every cycle.

Then:

```powershell
uvicorn app.main:app --port 8000          # docs: http://localhost:8000/docs
```

The demo clips are 2025 Prayagraj Maha Kumbh news footage standing in for Nashik cameras. They are
listed with their sources in `data\india_dataset\sources.csv`. Their `area_m2` values are rough visual
estimates, so their densities and risk levels are illustrative only.

To replace a zone's estimate with a measured area, calibrate it from its camera view: click a
rectangle measured on the ground (Google Maps or a tape), then the zone's outline, with
`python -m tools.calibrate_zone --zone <ID> --method google_maps` (methods: `google_maps`, `tape`,
`survey`, `other`). The guide is
[results/CALIBRATION_GUIDE.md](../results/CALIBRATION_GUIDE.md). The live pipeline then divides by the
calibrated area, and `python -m tools.calibration_report` shows how much each zone's persons/m² and
risk level change. No zone has been calibrated yet.

Without `MONGODB_URI` (or if Atlas cannot be reached at start-up), readings, incidents and alerts are
kept in memory, and `/health` shows `"storage": "memory"` instead of `"mongodb"`.

**B. With Docker (full pipeline, not yet verified).** Set `FRAME_SOURCE=redis` in `.env`.

```powershell
cd ..
docker compose up -d                      # Redis, MediaMTX (the database is Atlas, in the cloud)
cd backend
python -m app.camera_manager              # terminal 1: cameras -> Redis
uvicorn app.main:app --port 8000          # terminal 2: API + inference (GPU)
```

**C. Backend in a container (CPU only, not yet verified):**
`docker compose --profile app up -d --build`. The camera manager still runs on the host.

## Dashboard (frontend)

Vite + React + Tailwind CSS 3, pinned because v4 has no `npx tailwindcss init`. With the backend
running:

```powershell
cd frontend
npm install
copy .env.example .env      # optional: VITE_API_URL, default http://localhost:8000
npm run dev                 # http://localhost:5173
npm test                    # Vitest
npm run build               # production files in frontend\dist
```

To open it on a phone on the same Wi-Fi:

1. Start the backend with `--host 0.0.0.0`.
2. Set `VITE_API_URL=http://<laptop IP>:8000` in `frontend\.env`.
3. Run `npm run dev -- --host`.
4. Browse to `http://<laptop IP>:5173`.

## RTSP test streams (MediaMTX)

Download H.264 clips. YouTube's combined formats now stop at 360p, and AV1 may not decode in OpenCV:

```powershell
yt-dlp -f "bv*[height<=720][vcodec^=avc1]" -o "..\data\india_dataset\raw_videos\pandharpur_01.%(ext)s" "<YouTube URL>"
```

With `docker compose up -d`, every `data\india_dataset\raw_videos\<name>.mp4` is served in a loop at
`rtsp://localhost:8554/<name>`, with a browser preview at `http://localhost:8888/<name>`. MediaMTX
cannot read a file directly, so [mediamtx.yml](../mediamtx.yml) starts ffmpeg on demand.

Without Docker, you can publish a clip by hand. This needs `winget install Gyan.FFmpeg` and
`mediamtx.exe` running:

```powershell
ffmpeg -re -stream_loop -1 -i ..\data\india_dataset\raw_videos\pandharpur_01.mp4 -c copy -f rtsp rtsp://localhost:8554/pandharpur_01
```

## Alert channels

Set `ALERT_CHANNEL` in `.env` to `console` (default), `telegram`, or `all`; comma-separated
combinations work too. Test it with `python -m tools.send_test_alert` (option `--channel`).

| Channel | `.env` keys |
|---|---|
| console | none |
| telegram | `TELEGRAM_BOT_TOKEN` (from @BotFather), `TELEGRAM_CHAT_ID` (send the bot /start once, then read it from `https://api.telegram.org/bot<TOKEN>/getUpdates`) |

SMS through Twilio was removed: India's DLT registration rules block or delay unregistered SMS, and
Telegram needs no registration. Asking for `sms` gives an error (`backend/app/alert_dispatcher.py`).
To alert several guards, add the bot to a Telegram group and use the group's chat id (a negative
number).

## Database (MongoDB Atlas)

Readings, incidents and alerts go to MongoDB Atlas, in database `MONGODB_DB` (default `kumbhmela`).
The fields are listed at the top of [backend/app/store.py](../backend/app/store.py).

| Collection | One document per | Index |
|---|---|---|
| `zones` | camera zone (`_id` = zone id; camera passwords hidden) | |
| `zone_readings` | reading: zone, time, pressure, density, turbulence, count, risk level | zone + time |
| `incidents` | continuous ORANGE/RED period, with its peak values | zone + open/closed; start time |
| `alerts` | alert, with its Telegram/console deliveries nested | time |

Setup (free tier, once):

1. Sign up at https://www.mongodb.com/cloud/atlas/register and create a free **M0** cluster in the
   **Mumbai (ap-south-1)** region, the closest one.
2. **Database Access:** add a database user with a password (role "Read and write to any database").
3. **Network Access:** add your current IP address. If you switch networks (college, home, phone
   hotspot), add each one or, for the demo only, allow `0.0.0.0/0`.
4. **Database > Connect > Drivers > Python:** copy the `mongodb+srv://...` string, put the password
   in it, and paste it into `.env` as `MONGODB_URI`. Never commit it.
5. Start the backend: `/health` should say `"storage": "mongodb"`. Collections and indexes are
   created on first use; there are no migrations.

Writes are queued and saved by a background thread, so a slow or dropped connection never delays the
dashboard. While Atlas is unreachable, up to 50,000 writes are kept and retried every 2 s, then saved
in order.

Storage estimate (a calculation, not measured): a reading takes about 180 bytes, which is about 10 MB
per camera per day of non-stop running, with indexes. On that estimate the free 512 MB lasts about 12
days with 4 cameras running 24 h, so export or delete old `zone_readings` before then.

To run the store tests against a real cluster, set `TEST_MONGODB_URI`. They use, then drop, a
`kumbh_pytest` database.

Every reading, incident and alert stores `model_kind`, the kind of weights that made it. Data made
with demo or provenance-less weights is never returned unless `DEMO_MODE=1`. Data from before the tag
existed is moved out with `tools.quarantine_demo_data`. The tool copies it to
`<collection>_demo_backup` and only then deletes it from the live collection. Without `--apply` it is
a dry run:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.quarantine_demo_data --legacy-before 2026-10-09T00:00:00Z          # dry run
..\venv\Scripts\python.exe -m tools.quarantine_demo_data --legacy-before 2026-10-09T00:00:00Z --apply
```

On 2026-10-09 this moved the demo model's 17,737 readings (2026-10-08 14:23–17:34 UTC), 2 incidents
and 36 alerts; 2,245 real readings were kept (`results/qa_quarantine_apply.log`, a local log that is not in
git).

## Testing

Backend (from `backend\`): `python -m pytest`. Dashboard (from `frontend\`): `npm test`.

On a laptop with little memory (the project laptop has 7.6 GB of RAM), a single pytest process can run
out of memory. `scripts\test_low_memory.ps1` runs each test file in its own process, on the CPU, with
`ALERT_CHANNEL=console` and in-memory storage:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test_low_memory.ps1
```

It writes each file's output to `results\public_finetune\tests\`, replacing the logs already there.

The tests never send real alerts or use the real database. They use a fake alert channel
(`backend/tests/fakes.py`), a mocked HTTP connection for Telegram, and mongomock. The last full run
(29 Nov 2026) gave 426 backend tests passed, 1 skipped, 0 failed, and 107 dashboard tests passed
([results/project_status.md](../results/project_status.md), section 5).
