# API reference

REST and Socket.IO interface of the backend (`backend/app/main.py`, `video_api.py`, `auth.py`). Moved
here from the old README (29 Nov 2026); the route list was checked against the code on that date.
Interactive docs: http://localhost:8000/docs while the backend runs.

Every `/api/` route needs a login token (`Authorization: Bearer <token>`), except `POST /api/auth/login`.
Video, job and report routes, deleting a zone, and running inference by hand are admin-only. See
[USER_GUIDE.md](USER_GUIDE.md#accounts-and-roles).

## REST

| Method | Path | Description |
|---|---|---|
| POST | `/api/auth/login` | `{username, password}` → `{token, expires_at, user}`; 401 for a wrong username or password |
| POST / GET | `/api/auth/logout` / `/api/auth/me` | End the session (token revoked) / who is logged in |
| GET | `/health` | Public. Status, `model_loaded`, `detector`, `hybrid`, zones, storage (mongodb/memory), frame source, camera heartbeats, `last_cycle_s`, `server_time` |
| GET | `/api/config` | Risk thresholds (`yellow`, `orange`, `red`), burst interval, smoothing window, alert cooldown |
| GET | `/api/zones` | Zone configs (camera passwords hidden) |
| GET | `/api/zones/{zone_id}/status` | Latest reading: density, turbulence, pressure, risk_level, count, exits, `server_time` |
| GET | `/api/zones/{zone_id}/history?limit=150` | Last N readings, oldest first (for the trend chart) |
| GET | `/api/zones/{zone_id}/exits?top_k=3` | Best exits under current crowd pressure (Dijkstra) |
| GET | `/api/zones/{zone_id}/snapshot.jpg` | Latest analysed camera frame (at most 960 px wide) |
| GET | `/api/zones/{zone_id}/density.png` | CSRNet density map as a transparent overlay, same size as the snapshot |
| GET | `/api/zones/{zone_id}/detections.png` | YOLO person boxes as a transparent overlay, same size (503 without the detector) |
| GET | `/api/zones/{zone_id}/gradcam.png` | Grad-CAM of the predicted count as a transparent overlay, same size |
| POST | `/api/zones/{zone_id}/infer` | Run inference now on the zone's newest frames |
| GET | `/api/alerts/recent?limit=20` | Recent alerts, newest first, each with its deliveries per channel |
| GET | `/api/incidents?limit=50` | Recent incidents (continuous ORANGE/RED periods) |
| POST | `/api/alerts/{id}/ack` | Acknowledge an alert (stores who and when; emits `alert_ack`); 404 if unknown |
| GET | `/api/site-map` | Schematic node positions (`config/site_map.json`) and every walkway with its length |
| GET | `/api/reports/alerts` (`/incidents`) | Alert (incident) history, newest first; filters `zone_id`, `level` (repeatable), `since`, `until` (epoch s), `limit` |
| GET | `/api/reports/summary` | Per zone: readings, peak count / density / pressure with times, highest level, seconds at each level; filters `zone_id`, `since`, `until` |
| GET | `/api/video/options` | Upload limit, file types, model (trained/demo/untrained), whether Telegram is available, exit-map locations |
| POST | `/api/videos?filename=<name>` | Upload a video as the raw request body; 415 wrong type, 413 too large, 422 not decodable |
| POST | `/api/videos/{video_id}/analyse` | `{name, area_m2, graph_node?, telegram_alerts}` → queued job |
| POST | `/api/videos/{video_id}/live` | Same body → the video loops as a new live zone |
| DELETE | `/api/zones/{zone_id}` | Remove a video zone (409 for a configured camera) |
| GET | `/api/jobs`, `/api/jobs/{job_id}` | Jobs: `queued` / `running` (+ `progress`) / `done` / `failed` (+ `error`) |
| DELETE | `/api/jobs/{job_id}` | Delete a job and its files (stops it if running) |
| GET | `/api/jobs/{job_id}/results` (`.csv`) | Summary, per-sample readings, alerts, exits at the peak (or the readings as CSV) |
| GET | `/api/jobs/{job_id}/samples/{i}/frame.jpg` (`density.png`, `detections.png`, `gradcam.png`) | One analysed frame and its overlays |
| POST / GET | `/api/jobs/{job_id}/annotated` / `annotated.mp4` | Render, then download, the annotated MP4 |

Zone endpoints return 404 for an unknown zone. The image endpoints return 503, with a `detail` reason,
when there is no frame or no model yet. They also send an `X-Frame-Timestamp` header with the frame's
capture time. Times are Unix epoch seconds; `server_time` lets a client judge a reading's age without
trusting its own clock.

## Socket.IO

Path `/socket.io`. Connect with `auth: {token}`; the connection is refused without a valid token.

| Event | Payload |
|---|---|
| `density_update` | Every 2 s per zone, sent as soon as that zone is processed: `{zone_id, name, timestamp, server_time, density, turbulence, pressure, raw_pressure, risk_level, count, samples, exits: [{exit, cost, path}], count_method, density_count, detection_count, grid: {rows, cols, counts, density, hotspot}, hotspot, gate_actions: [{kind, text, gates}]}`. `pressure` is the 30 s mean that sets `risk_level`. |
| `alert` | `{id, zone_id, risk_level, message, timestamp, incident_id, delivered, deliveries: [{channel, recipient, delivered, latency_ms, error}], hotspot, gate_actions, acknowledged_by, acknowledged_at}`, the same shape as `/api/alerts/recent` |
| `alert_ack` | The same alert, once someone acknowledges it |
| `video_job` | A job's state (as `/api/jobs/{job_id}`), at most twice a second while it runs; `state: "deleted"` when it is deleted |
| `zones_changed` | `{added}` or `{removed}` when a video zone is added or removed |

`density_update` also carries `speed`, `surge_ratio`, `surge_fired` and `escalation`, and alerts carry
`reason` (`backend/app/worker.py`, `store.py`). The surge trigger is described in
[METHOD_NOTES.md](METHOD_NOTES.md#speed-surge-trigger-optional-off-by-default).
