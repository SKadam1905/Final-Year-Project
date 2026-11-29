# Dashboard user guide

How to use the dashboard: accounts, roles, the Command Centre, the classic view, video analysis,
reports and the viva demo. Moved here from the old README (29 Nov 2026).

Contents: [Accounts and roles](#accounts-and-roles) · [Command Centre](#the-command-centre) ·
[Classic dashboard](#classic-dashboard) · [Gate actions](#gate-actions) ·
[Video analysis](#video-analysis-uploaded-videos) · [Viva demo script](#viva-demo-script-about-3-minutes)

## Accounts and roles

The dashboard and every `/api/` route need a login; `/health` stays public. Users live in
`config/users.json` with PBKDF2-SHA256 password hashes. The file is git-ignored and never holds a
plain password. Add, change or remove users with:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.create_user admin1 --role admin --name "Control Room"   # asks for the password
..\venv\Scripts\python.exe -m tools.create_user officer1 --role officer --generate         # prints a new password once
..\venv\Scripts\python.exe -m tools.create_user --list
..\venv\Scripts\python.exe -m tools.create_user officer1 --delete
```

The first run also adds a random `SECRET_KEY` to `.env`. It signs the session tokens, which last 8 h
(`SESSION_HOURS`). Changing it logs everyone out. No restart is needed after adding a user.

| Role | Can |
|---|---|
| **admin** (Control Room Admin) | Everything: Command Centre, acknowledge alerts, Video analysis (upload, test cameras), Reports |
| **officer** (Security Officer) | Command Centre, acknowledge alerts, the classic view |

A missing or expired token gets 401 with the reason, and the dashboard returns to the login page and
says why. A wrong role gets 403. The Socket.IO connection is refused without a valid token. In the
code, `/api/video`, `/api/jobs` and `/api/reports`, deleting a zone, and running inference by hand are
admin-only (`backend/app/auth.py`).

## The Command Centre

`#/`, after login: a dark control-room view for a projector.

- **Top bar:** title, LIVE / DISCONNECTED, clock, the user and role, Enable sound / mute, logout, and
  the views (Command Centre; Video analysis and Reports for admins; Classic view).
- **KPI strip** (live; counters ease to new values): people now, zones at each risk level, the highest
  risk and where, unacknowledged alerts, cameras online / total, the active model.
- **Ghat map:** the exit graph drawn from `config/site_map.json`, labelled *Schematic map, not to
  scale*. The positions are a layout, not surveyed coordinates; replace them when a site map exists.
  - Camera nodes are coloured by live risk, with the word and icon, and pulse at ORANGE/RED. Hover for
    the figures; click or press Enter to select.
  - Walkways get thicker and warmer with live crowd pressure.
  - The selected zone's best route to the safest gate is an animated line.
  - Nodes fed only by a test video are marked TEST.
- **Side panels for the selected zone:**
  - the camera every 2 s, with None / Detections / Density heatmap / Grid + hotspot;
  - a 10-minute chart of density (on the risk bands) and people;
  - turbulence, the counting method and the hotspot;
  - the safest exit with two alternatives, and the gate actions;
  - camera status.
- **Alerts:** the live feed, filterable by level and "unacknowledged only", with Acknowledge (who and
  when are stored). An unacknowledged RED alert shows a full-width banner on every page, and the siren
  repeats every 30 s until someone acknowledges it.

## Classic dashboard

The original dashboard is unchanged at `#/classic`. What a guard sees:

- **Header:** a Live / Disconnected indicator driven by the Socket.IO connection, and the time of the
  last update.
  - **Enable sound:** once clicked, every new RED alert plays a siren and every ORANGE alert a short
    double beep (Web Audio API, no sound files), each alert once.
  - The button then becomes a mute toggle, remembered in this browser.
- **Zone cards,** sorted highest risk first. Each shows:
  - a risk badge with an icon, a word and a description, never colour alone;
  - people, density, turbulence and crowd pressure;
  - which model counted ("YOLO detection" or "CSRNet density map");
  - the hotspot (the most crowded grid cell);
  - the **gate actions** for its level, and the top three exits with their paths.
- **No signal:** a zone with no reading for 10 s turns grey and says "No signal"; every zone does
  while disconnected. A no-signal zone ranks above YELLOW, because nobody is watching it.
- **Zone details** (click a card):
  - the camera snapshot every 2 s;
  - an overlay toggle: camera only / density heatmap / detections (YOLO person boxes) / Grad-CAM;
  - a 3x3 grid with the people in each cell and the hotspot outlined;
  - crowd pressure for the last 5 minutes, with the yellow, orange and red thresholds drawn as
    labelled lines.
- **Alerts:** recent alerts, with failed Telegram deliveries flagged; new ones are added live. A RED
  alert shows a full-width banner until dismissed, including a RED raised in the 10 minutes before the
  page was opened.
- **Reports** (`#/reports`, admins):
  - alert and incident (ORANGE/RED period) history, filtered by zone, risk level and time range;
  - a per-zone summary: peak people, peak density, peak pressure, and time at each level;
  - CSV export of each table, and **Print** for a clean printout.

## Gate actions

Gate actions (`backend/app/gate_actions.py`) follow from the risk level and the exit graph. "Gates
feeding a zone" are those within 1.5x the nearest gate's walking distance.

| Level | Actions |
|---|---|
| GREEN | Normal operation |
| YELLOW | Monitor the crowd (at the hotspot); prepare marshals at the feeding gates |
| ORANGE | Hold inflow at the nearest feeding gate; open the best other exit (live, congestion-weighted) |
| RED | Stop inflow at all feeding gates; open all exits; announce the route out |

Telegram and dashboard alerts carry the hotspot and these actions. The exit graph is a schematic
placeholder, so the gate names and routes are illustrative until a real Ramkund map is used.

## Video analysis (uploaded videos)

**Video analysis** in the dashboard header (`#/video`, admins) opens an upload page. A recorded crowd
video goes through exactly the live cameras' pipeline, so its numbers compare directly with the live
zones:

- one burst of 5 consecutive frames every 2 s of *video* time (timestamps from the file, not the clock);
- CSRNet on the middle frame and optical-flow turbulence across the burst;
- crowd pressure, and a fresh 30 s risk engine.

1. Choose the file (MP4, AVI, MOV or MKV, up to 500 MB). The backend opens it with OpenCV and rejects
   files it cannot decode, whatever their extension.
2. Name the zone and give the **visible area**: the approximate ground area the camera sees (e.g.
   20 m × 15 m = 300 m², typed directly or as width × length). Density and risk depend on it.
3. Optionally pick its **location on the exit map**, for exit advice. This never changes the exit
   advice for the live zones.
4. **Send Telegram alerts for this video** is off by default. When it is on, every message starts with
   `[VIDEO TEST]`. Dashboard alerts from a video zone always carry that prefix.
5. Upload (with a progress bar), then pick one of:
   - **Analyse once:** the whole video is processed in the background and a report opens.
   - **Add as live camera:** the video loops as a new zone (`VIDEO_1`, ...) on the live dashboard,
     tagged "Test video". Remove it from the Video analysis page.

Shot changes and camera movement are handled the same way as on the live cameras
(see [METHOD_NOTES.md](METHOD_NOTES.md)):

- **Scene cut:** a sample whose burst spans a cut is skipped. It is left out of the risk average and
  the summary, shown as a gap in the charts, and flagged `scene cut` in the CSV.
- **Moving camera** (pan, drone, handheld): the camera's motion is removed before turbulence. The
  sample is shaded on the charts and flagged `moving camera` in the CSV, and `camera_motion_px` gives
  the estimate.

**The report** shows:

- the video length, peak count, density and pressure with their times, the highest risk level, and
  the time spent at each level;
- a pressure timeline with the yellow/orange/red lines, and a count + turbulence chart;
- for any point (click it, or use the slider): that frame with the density heatmap, the YOLO
  detections or Grad-CAM, plus the 3x3 grid with its hotspot;
- the exits at the peak, and the alerts.

The CSV records which model gave each count (`count_method`) and both models' counts. Downloads are the
results CSV and an annotated MP4, rendered on request (slow). The code tries H.264 first and falls back
to `mp4v` (`backend/app/video_analysis.py`). On the project laptop OpenCV cannot load the H.264
encoder, so the file is `mp4v`, which some browsers will not play inline. An orange note appears
whenever the loaded model is a demo or untrained model rather than trained weights.

**How analyses run:**

- One at a time, in a background queue. They work only between live cycles and back off while a live
  cycle uses more than 80% of its 2 s budget, so live monitoring stays on time.
- Progress arrives over Socket.IO; the page polls every 2 s if the socket is down.
- Uploads and results are kept in `data\uploads\` (git-ignored). `UPLOAD_DIR` and `VIDEO_MAX_MB` in
  `.env` change the folder and the size limit.
- Finished analyses survive a restart. Video zones do not: add them again after restarting.

To try it without trained weights, generate the demo model with
`venv\Scripts\python.exe scripts\make_demo.py`. It writes `data\demo\` (git-ignored): a CSRNet that
predicts about 700 people on any frame, a synthetic clip and 4 demo zones. Then point
`ZONES_CONFIG`, `CSRNET_WEIGHTS` and `FRAME_SOURCE` at them and set `DEMO_MODE=1`; the script prints
the commands. The backend refuses demo weights without `DEMO_MODE=1`, and the report says when a demo
model was used.

## Viva demo script (about 3 minutes)

Before the viva:

- Run `scripts\start_demo.ps1`, open http://localhost:5173 on the projector, log in and click
  **Enable sound**. The Command Centre (`#/`) is the main screen; the same steps also work in the
  classic view (`#/classic`).
- Keep a phone with Telegram on the same Wi-Fi.
- The three demo clips read GREEN, because their area estimates are large. To show an escalation, add
  a clip on the Video analysis page as a live camera with a small visible area (e.g. 20 m²). It is
  tagged "Test video" and its alerts start with `[VIDEO TEST]`. **Say so when presenting:** the RED
  level comes from the chosen area, not from a calibrated camera.

1. **The live board.** "Each card is one camera zone. The badge carries the level in words, not just
   colour, because guards read this in sunlight." Point at people, density, turbulence and pressure.
2. **Escalation.** As the dense clip plays, the zone's pressure rises through YELLOW to ORANGE: the
   card moves to the top and an alert appears with its exit route. At RED the full-width banner
   appears. ORANGE and RED alerts both go to Telegram when it is configured.
3. **Why the system thinks so.** Open the zone. Show the camera, then the density heatmap ("where
   CSRNet counts people"), then Grad-CAM ("which pixels drove the count"). The chart shows pressure
   crossing the dashed thresholds. Mention the 30 s smoothing and its delay.
4. **Exit routing.** The recommended exits avoid crowded areas: the cost of leaving an area is
   multiplied by 1 + its pressure.
5. **Failure handling.** Stop the backend: the header turns Disconnected and every card says "No
   signal" instead of showing a stale level. Restart it, and everything reconnects by itself.
6. **Honest limits.**
   - It is a prototype on recorded footage.
   - Density needs per-camera calibration, and no zone is calibrated yet.
   - The exit graph is schematic.
   - The live model is the CSRNet authors' public model: MAE 71.8 on Part A, against the paper's 68.2.
