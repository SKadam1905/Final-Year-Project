# Method notes

How the risk score, turbulence and the other processing steps work, written for the thesis. Moved here
from the old README (29 Nov 2026) and checked against the code. Where a number has no result file behind
it, it is marked "not yet verified".

Contents: [Risk levels](#risk-levels-and-alerts) · [Turbulence](#turbulence) ·
[Camera motion](#camera-motion) · [Scene cuts](#scene-cuts) ·
[Speed surge](#speed-surge-trigger-optional-off-by-default) · [Other notes](#other-notes) ·
[Ethics and privacy](#ethics-and-privacy)

## Risk levels and alerts

`pressure = density × (1 + k × turbulence)` with k = `PRESSURE_K` = 0.5 (`backend/app/risk_engine.py`).

- **density** is persons/m²: the zone's count divided by its ground area. That area is a calibrated
  area if the zone has one, otherwise the zone's `area_m2` estimate. No zone is calibrated yet.
- **turbulence** is 0–1, from optical flow.

The level is set by the **mean of the last 15 readings within 30 s** (one reading every 2 s), not by
the newest reading alone.

| Level | Smoothed pressure | What happens |
|---|---|---|
| GREEN | below 2.0 | Dashboard only |
| YELLOW | 2.0 to below 4.0 | Dashboard warning; gate actions: monitor, prepare marshals |
| ORANGE | 4.0 to below 6.0 | Alert on the configured channels (console / Telegram) with the exit route and gate actions; dashboard double beep |
| RED | 6.0 and above | The same alert; a full-width dashboard banner, and a siren that repeats every 30 s until acknowledged |

**When alerts are sent** (`AlertPolicy` in `backend/app/alert_dispatcher.py`):

- Only for ORANGE and RED.
- At most one alert per zone per 10 minutes (`ALERT_COOLDOWN_S` = 600).
- An escalation, such as ORANGE → RED, always fires at once.
- A zone that stays RED gets a reminder after the cooldown, not a message every 2 s.

**Why the plan's "all channels" for RED is not used:** ORANGE and RED go to the same channels.

**The cost of the 30 s average.** It suppresses one-reading spikes, but it delays alerts and can hide
short surges. Calculated by running the real `RiskEngine` on synthetic pressure steps
([results/project_status.md](../results/project_status.md), section 6.2; calculated from the code, not
measured on video):

- pressure jumping from 1.0 to just above RED (6.2) shows RED after 15 readings: **28 s**;
- a jump to 9.0 takes 18 s, and a jump to 20.0 takes 6 s;
- a 10-second spike to pressure 7 (RED level) only shows YELLOW.

Report this smoothing delay separately from alert delivery time (plan §4.6). Neither has yet been
measured end to end on video.

**Units and naming.** `density × (1 + k·turbulence)` is *inspired by* Helbing et al. (2007), whose
crowd pressure is density × local velocity variance in physical units. Describe it that way, not as
Helbing's formula. With k = 0.5, a fully turbulent crowd scores 1.5× its density, so the thresholds
stay in "persons/m² equivalent" units. k has not been tuned on real clips.

## Turbulence

Turbulence is `1 − |mean v|² / mean |v|²` over the moving pixels of each 32×32 block
(`backend/ml/optical_flow.py`).

- It is 0 for an orderly stream and near 1 for counter-flow.
- The standard deviation of flow angles is not used, because angles wrap at ±180°: a crowd walking
  left would read as maximum turbulence.
- Flow is Farneback, on bursts of 5 consecutive frames, never on frames 2 s apart.

On UMN, turbulence separates panic from normal walking poorly: AUC 0.594 against the plan's target of
above 0.80 ([results/umn_validation.md](../results/umn_validation.md)). Once the position in the clip is
controlled for, the AUC is 0.515, about chance ([results/umn_speed_surge.md](../results/umn_speed_surge.md)).

The dashboard's LOW / MEDIUM / HIGH turbulence label uses bands at 0.3 and 0.6. These bands only change
the label, not the risk, and UMN gives no support for them.

## Camera motion

For each frame pair, an affine model of the whole-frame motion is fitted to the flow with RANSAC. When
it explains at least half the frame and moves it by at least 1 px/frame (at 640 px wide), it is
subtracted from every pair of the burst before turbulence, and the sample is marked "moving camera".

Slower whole-frame motion is left alone, because a dense crowd walking one way across the whole view
looks exactly like a slow pan.

- A unit test checks that a panning camera gives the same turbulence as a fixed one
  (`test_panning_camera_is_removed_so_turbulence_matches_a_fixed_camera` in
  `backend/tests/test_optical_flow.py`).
- The old README quoted 0.05 → 0.29–0.31 for a pushing crowd filmed while panning. No result file
  records it, so it is **not yet verified**.

Set `"fixed_camera": true` on a zone in `config/zones.json` to switch the correction off for a
pole-mounted CCTV camera.

## Scene cuts

A burst whose frames span a change of shot is skipped and recorded as "scene cut". It gives no reading
and is kept out of the 30 s risk average and the video summary.

A pair of frames counts as a cut when either:

- its hue-saturation histogram jumps (Bhattacharyya distance ≥ 0.3), or
- its grey levels jump far more than the burst's other pairs.

A code comment in `backend/ml/optical_flow.py` records that frames within one shot of news footage stay
below about 0.25, and that real cuts measured 0.4–0.75. Whether the flags on the real clips were right
has not been checked by hand.

## Speed-surge trigger (optional, off by default)

`backend/app/surge.py`. The surge ratio is the zone's mean crowd speed divided by its median over the
previous `SURGE_HISTORY_S` (10) seconds, so it adapts to each camera's normal pace. The ratio is always
computed and shown on the dashboard.

With `SURGE_TRIGGER=1`, a zone already at `SURGE_MIN_LEVEL` (YELLOW) or above is raised to at least
ORANGE, with "speed surge" in the alert, when `SURGE_CONSECUTIVE` (2) readings in a row reach
`SURGE_RATIO` (1.10). This works outside the 30 s average.

On UMN (leave-one-scene-out, two readings in a row) it caught 9 of 11 panics, with 0.71 false alarms per
minute of normal walking ([results/umn_speed_surge.md](../results/umn_speed_surge.md)). UMN is sparse
and staged, so measure false alarms on your own normal footage before switching it on:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.surge_false_alarms <long normal video>
```

A scene cut between two bursts is not detected, so edited news footage can fake a surge.

## Other notes

- **Density-weighted turbulence (optional).** `TURBULENCE_WEIGHTING=density` weights each flow vector
  by the CSRNet density at that spot, so moving water, flags and sky add nothing. With no density map,
  or a uniform one, it equals the default `frame` score. On the Kumbh clips the two agree closely
  (r 0.89–0.92, [results/kumbh_check.md](../results/kumbh_check.md)), but the density maps there miss
  most of the people. It stays off; `scripts\turbulence_roc.py --compare-density` compares the two on
  UMN.
- **Heatmap scale.** Density heatmaps (live overlay, video report, annotated MP4) use one fixed
  persons/m² colour scale tied to the risk thresholds: green at 0, yellow at 2, orange at 4, red at 6,
  dark red from 7. They are never rescaled per frame, so a sparse scene stays faint green. The
  dashboard and the report show the colour key.
- **Flow resolution.** Farneback runs on frames downscaled to `FLOW_MAX_WIDTH` (320 px). Vectors are
  scaled back to full-resolution pixels, and the window and block sizes (given for 640 px) scale with
  the width. On the synthetic test clip, 320 px takes 50.4 ms per burst: 4.3× faster than 640 px and
  18.2× faster than full 1280 px, with r = 0.998 against the full-resolution score
  ([results/flow_speed_vs_accuracy.md](../results/flow_speed_vs_accuracy.md)). Not yet re-checked on
  real footage.
- **Model selection** uses a validation split taken from the training set, so the test MAE is genuinely
  held out.
- **Exit routing.** Dijkstra over the walkway graph (`backend/app/exit_router.py`). Pressure in an area
  multiplies the cost of every walkway leaving it by `1 + pressure` (clamped to 0–10), so routes avoid
  RED areas. The graph's 11 nodes, layout and distances are placeholders until measured on a site map.

## Ethics and privacy

- The system processes density maps, not identities. CSRNet outputs a heat map of how many people are
  where; no face recognition or tracking is done.
- Only aggregate readings (counts, densities, risk levels) are stored in the database. Frames live in
  memory or Redis for seconds and are never written to the database. Uploaded videos for the Video
  analysis page are kept on disk in `data/uploads/` (git-ignored).
- Camera passwords are removed from the zone records before they reach Atlas, and RTSP credentials are
  hidden in API responses.
- India-dataset frames and news footage are kept out of git and must not be published. Release only
  density maps and head-point coordinates, and cite every source video (`sources.csv`).
- The Digital Personal Data Protection Act, 2023 applies to any live CCTV deployment. Do a Data
  Protection Impact Assessment and get Mela-authority approval first.
