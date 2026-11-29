# Project status review: 29 November 2026

A read-only check of how much of the project is complete. Every status below comes from the code,
the tests or a result file in this repository, not from the README tables or the review slides.
Where I could not check something from a file, I say so.

**What was checked:** branch `public-finetune` at commit 448bb1f (3 commits ahead of `main` and
`origin/main`, which are both at 61a200e), the code in `backend/`, `frontend/` and `scripts/`, the
files in `results/`, `data/` and `config/`, the plan
(`../Nashik_Kumbh_Mela_2027_Implementation_Plan_v2.docx`), the newest review deck
(`../Kumbh Crowd Safety – Progress Review presentation.pptx`, 9 Oct 2026), `git log` and `git status`.

**Nothing was changed:** no code, `.env`, weights, data or existing results were changed. No training
ran, and nothing was committed. This file is the only new file in the project.

## In short

- **Most of the software is built and tested:** 426 backend and 107 dashboard tests pass today, with
  0 failures. The live pipeline, dashboard,
  login, alerts, reports and video analysis all work on the recorded Kumbh clips.
- **The weak part is proof on real data.** The counting model is the CSRNet authors' public model.
  On the 14 counted Kumbh frames, the hybrid count has a 45% error, and 89% on aerial views. Our own
  Part A training stopped at a validation MAE of 144 (the paper reports 68.2). No zone is calibrated, so the
  persons/m² values and risk levels on the demo clips are guesses.
- **Turbulence failed its validation target:** its UMN AUC is 0.594 (the plan's target is above 0.80).
  The speed-surge rule does better on UMN, but it is switched off and was never tested on dense crowds.
- **`jhu_ft_best.pth` has not been evaluated on ShanghaiTech Part A or the Kumbh frames.** Its only
  results are on JHU-CROWD++, at 1024 px, in files that are not committed.
- **None of the college deliverables have been started:** thesis chapters, demo video, India
  fine-tuning data. The thesis folder holds only `.gitkeep` files.

---

## 1. Status of each area

Status scale: **Done and verified** (works, checked on real data or in a real browser) ·
**Built but not validated** (code and tests exist, not proven on real data) · **Partly done** ·
**Not started**.

### 1. Video input and processing

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Recorded clips, uploads, one 5-frame burst every 2 s per zone | Done and verified | `backend/app/worker.py`, `camera_manager.py`, `video_analysis.py`; `test_worker`, `test_video`, `test_frame_queue` pass. A 10-minute browser run on the 3 Kumbh clips had 0 errors and a slowest cycle of 0.84 s (`results/qa_longrun.log`). | Nothing major. |
| Scene-cut and camera-motion handling | Built but not validated | `backend/ml/optical_flow.py`, `test_optical_flow`. The motion correction (0.05 → 0.29–0.31) was shown on synthetic scenes only (README, Method notes). On real clips it flagged cuts and moving-camera samples (`results/kumbh_check.md`), but nobody checked whether those flags were right. | Optional: hand-mark the cuts and pans in one real clip and count hits and misses. |
| RTSP through MediaMTX + Redis (the Docker path) | Built but not validated | `docker-compose.yml`, `mediamtx.yml`, `camera_manager.py`; the tests use fakeredis. No log or result shows Docker ever running; the README says it needs WSL 2 and virtualisation. | Run it once on a machine with Docker, or say in the thesis that the demo uses `FRAME_SOURCE=local`. |

### 2. Crowd counting and model training

| Area | Status | Evidence | What remains |
|---|---|---|---|
| CSRNet with the authors' public Part A weights (the active model in `.env`) | Done and verified | On 182 Part A test images: MAE 71.8, RMSE 120.2 (paper: 68.2 / 115.0) (`results/public_pretrained/csrnet_summary.md`). | Nothing. |
| Our own CSRNet trained on Part A | Partly done | The run ended by early stopping at epoch 134. Its best validation MAE was 144.4, at epoch 94, on 30 validation images (`results/train_status.txt`, `results/train_log.csv`). Epochs 74–134 of that log are not committed. It was never tested on the test set, which is correct, because it cannot beat 71.8. There is no `training_curve.png`. | Plot the curve. Explain in the thesis why it reached 144 rather than about 68. Do not claim a trained-here Part A model. |
| JHU-CROWD++ fine-tune (`backend/ml/weights/jhu_ft_best.pth`) | Partly done | Ran on 2 Nov and stopped early after 83 epochs (best MAE on the 200-image val subset: 70.6, at epoch 63). JHU test, 1,600 images at 1024 px: **MAE 97.2 / RMSE 337.2**, against 116.8 / 481.3 for the starting public weights (`results/public_finetune/final_eval.csv`, untracked). **Not evaluated on Part A or the Kumbh frames** (see 6.1). | Evaluate on Part A and the Kumbh frames. Commit the logs and write a short results file. Decide which weights go live. |
| YOLOv8s person detection + hybrid rule | Done and verified (accuracy weak) | yolov8s takes 19.3 ms per frame and finds 0 people in the aerial clip (`results/yolo_benchmark.md`). On the 14 Kumbh frames the hybrid error is 45.3% overall and 89.3% on aerial views (`results/kumbh_eval_baseline.md`). | Better accuracy on aerial and dense views needs a better-adapted model (India fine-tuning). |

### 3. Density, zone calibration and turbulence

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Persons/m², 3×3 grid, hotspot | Built but not validated | `backend/app/calibration.py`, `test_calibration`. The zone areas in `config/zones.json` (3000 / 800 / 1500 m²) are "rough visual estimates", in the file's own words. The README says the 3 demo clips always read GREEN. | Calibrate at least one zone and check against a known count (plan §4.5). |
| Zone calibration tool (homography) | Built but not validated | `backend/tools/calibrate_zone.py`, `test_calibrate_zone`. Every zone has `"calibration": null`, and `results/zone_calibration.md` does not exist. | Measure one real rectangle, calibrate, and run `tools.calibration_report --run`. |
| Turbulence score | Partly done | Validated on UMN: **AUC 0.594** against the plan's target of above 0.80. The 0.3 band catches 3 of 11 panics and the 0.6 band none (`results/umn_validation.md`). Once the position in the clip is controlled for, its AUC is 0.515, about chance (`results/umn_speed_surge.md`). | Write it up as a negative finding and decide whether turbulence stays in the formula. |
| Speed-surge trigger | Built but not validated | `backend/app/surge.py`, `test_surge`. On UMN only: 9 of 11 panics caught, 0.71 false alarms per minute (`results/umn_speed_surge.md`). `.env` has no `SURGE_TRIGGER` line, so it is off. | Test it on dense footage and decide whether to switch it on for the demo. |

### 4. Risk levels and alert delay

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Pressure formula, 4 levels, 30 s average | Built but not validated | `backend/app/risk_engine.py`, `test_risk_engine` passes. k = 0.5 was never tuned on clips (plan §4.3). The 2 / 4 / 6 thresholds were never checked on calibrated footage. The false-positive rate (plan target: below 5% on a 30-minute normal clip) was not measured. | Measure false alarms on 30 minutes or more of normal footage, and justify k. |
| Delay added by the 30 s average | Not started (as a measurement) | No results file. I computed it during this review by running the real `RiskEngine` on step inputs (see 6.2): **28 s** to reach RED for a step just above RED, and a 10-second surge at pressure 7 never gets past YELLOW. | Measure it on a video and write `results/alert_latency.md`. |
| Delivery delay (threshold → Telegram) | Not started | `latency_ms` is stored for each delivery (`backend/app/alert_dispatcher.py`), but it was never summarised. Plan target: under 5 s. | Send about 20 test alerts and report the median and maximum. |

### 5. Alerts and exit route recommendations

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Telegram alerts, 10-minute cooldown, escalation bypass | Built but not validated | `backend/app/alert_dispatcher.py`; `test_alert_dispatcher` uses a mocked HTTP connection. Slide 8 says alerts were tested on a phone, but there is no log or screenshot of it in the repo. On 9 Oct, Atlas held 0 live alerts (`results/qa_mongo_after.log`). The send runs inside the inference cycle (`worker.py:365`), so a slow send delays that zone's update. | Keep proof of one real alert: a screenshot plus its latency. Should do: send alerts off the inference cycle. |
| SMS | Not started (removed) | Twilio was removed. `build_channels` rejects `sms` (`backend/app/alert_dispatcher.py:102`). | Correct the slides, which still say SMS is "awaiting DLT". |
| Exit routes (Dijkstra) and gate actions | Built but not validated | `backend/app/exit_router.py`, `gate_actions.py`; tests pass. The graph has 11 nodes with made-up distances, a "schematic placeholder" in the file's own words. There is no timing benchmark (plan target: under 500 ms). | Build a real Ramkund walkway graph (for example from OpenStreetMap) and time it. |
| Dashboard siren | Done and verified | `frontend/src/sound.js`, `sound.test.jsx`. Browser check: the siren plays on arrival and again after 30 s, and stops once acknowledged (`results/ui_p5_browser.log`). | Nothing. |

### 6. Dashboard, login, logging and reports

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Command Centre and classic dashboard | Done and verified | `frontend/src/cc/*`, `frontend/src/components/*`; 107 dashboard tests pass. Browser screenshots in `results/ui/` and `results/qa/` (9 Oct). | Take fresh screenshots for the thesis. |
| Login and roles | Done and verified | `backend/app/auth.py` (PBKDF2, signed tokens); `test_auth`, `LoginPage.test.jsx`; `results/ui/p1_login_desktop.png`. | Nothing. |
| Logging to MongoDB Atlas | Done and verified | `backend/app/store.py`; `test_store` (mongomock). Atlas held 2,245 real readings on 9 Oct (`results/qa_mongo_after.log`). The test against a real database is skipped, because `TEST_MONGODB_URI` is not set. | Optional: run that test once against a throwaway database. |
| Reports, CSV export, print | Done and verified | `backend/app/reports.py`, `test_reports`, `ReportsPage.test.jsx`; Excel check in `results/qa_excel_check.log`; `results/qa/desktop_07_reports.png`. | Nothing. |
| Video analysis page | Done and verified | `test_video`; `results/qa/desktop_03`–`06*.png`. | Nothing. |

### 7. Evaluation

| Area | Status | Evidence | What remains |
|---|---|---|---|
| ShanghaiTech Part A | Partly done | Public weights: 71.8 / 120.2. Own model: validation only (144.4). `jhu_ft_best.pth`: not run. | Run `jhu_ft_best.pth` on the 182 test images, once. |
| JHU-CROWD++ | Partly done | `results/public_finetune/final_eval.csv` (untracked). The images were limited to 1024 px, so the numbers cannot be compared with full-resolution papers. The 500-image "val" score includes the 200 images used to choose the checkpoint. Only the 1,600-image test score is clean. | Commit the file and write a short note on what it does and does not show. |
| The 14 Kumbh frames | Partly done | Baseline and tiling runs with the public weights only (`results/kumbh_eval_baseline.md`, `kumbh_eval_tiling.md`). The frames hold small regions: 424.5 heads in all, about 30 per frame. The dense frame 03 is left out as unreadable. The two annotators differ by 23.3% on average. | Run it with `jhu_ft_best.pth`. Add a few dense frames, if possible with point annotations. |
| UMN (turbulence and surge) | Done and verified | `results/umn_validation.md`, `results/umn_speed_surge.md`. | Nothing; only the write-up. |
| Stress test (cameras per 2 s cycle) | Partly done | `results/stress_test.md` (8 Oct) used untrained weights, a synthetic clip and no YOLO. The current setup (CSRNet 1280 px + YOLO) was never stress-tested. At 1280 px only 2 cameras fit the cycle; 8 cameras fail in every setup. | Re-run with the current settings and the real clips. |
| Campus known-count test (risk accuracy, plan Q9) | Not started | No files. | Film a group of known size in a measured area. |
| False-alarm rate on normal footage | Not started | No files. | 30 minutes or more of normal crowd video. |

### 8. India-specific fine-tuning

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Dataset tools (intake, frames, crops, pre-annotation, CVAT import, split by location) | Built but not validated | `backend/tools/india_dataset.py`, `backend/ml/india_sources.py`, `frame_select.py`, `preannotate.py`; `test_india_pipeline` passes. Guides: `results/INDIA_FINETUNE.md`, `ANNOTATION_GUIDE.md`. No log shows the CVAT import run on a real CVAT export. | Run it on the first real videos. |
| India dataset and fine-tuned model (before/after) | Not started | `data/india_dataset/frames/` is empty. `sources.csv` lists only the 3 demo clips, which are kept out of training on purpose. There are no annotations and no `india_before/` or `india_after/` results. | Collect videos, annotate in CVAT, fine-tune and report (see section 3). |

### 9. Thesis, demo video and other deliverables

| Area | Status | Evidence | What remains |
|---|---|---|---|
| Thesis (7 chapters) | Not started | `thesis/chapters/` and `thesis/figures/` hold only `.gitkeep`. | Everything. |
| 90-second demo video | Not started | No video found in the repo or the parent folder. | Record it. |
| IEEE paper, copyright (slide 14) | Not started | No files. | Decide whether the team still wants them. |
| Progress review deck | Done (out of date) | `../Kumbh Crowd Safety – Progress Review presentation.pptx` (9 Oct). | Update before the next review (see 6.3). |
| README and `results/README.md` | Partly done | Both are detailed but have out-of-date sections (see 6.3). The last line of README.md is broken UTF-16 text. | Update. |
| Code release | Partly done | `main` = `origin/main` = 61a200e. The 3 Phase 7 commits are not pushed. Results files are uncommitted. There are no tags (plan: tag v1.0). | Commit, push and tag at the end. |

---

## 2. How complete is it?

| | Percentage |
|---|---|
| **(a) Software built** | **89%** |
| **(b) Validated and documented** | **48%** |

**How I calculated them.** I listed the 23 software parts the plan and slides ask for and gave each two
scores: 1 = yes, 0.5 = partly, 0 = no. Every part has the same weight.

- **(a) Built:** the code exists and its tests pass.
- **(b) Validated and documented:** it was checked on real data (or in a real browser) **and** the result
  is written in a results file. A clear negative result counts as validated: turbulence scores 1 here
  even though it failed its target.

For (b) I also added the 5 deliverables that are about documentation, not code: thesis, demo video,
README/results docs, paper, and release. They count for (b) only.

| # | Part | Built | Validated and documented |
|---|---|---|---|
| 1 | Video input: clips, uploads, bursts | 1 | 1 |
| 2 | RTSP / MediaMTX / Redis (Docker) | 0.5 | 0 |
| 3 | Scene cuts, camera motion | 1 | 0.5 |
| 4 | CSRNet with public weights | 1 | 1 |
| 5 | Own Part A training | 1 | 0.5 |
| 6 | JHU-CROWD++ fine-tune | 1 | 0.5 |
| 7 | YOLO + hybrid | 1 | 1 |
| 8 | Persons/m², grid, hotspot | 1 | 0 |
| 9 | Zone calibration | 1 | 0 |
| 10 | Turbulence (UMN) | 1 | 1 |
| 11 | Speed-surge trigger | 1 | 0.5 |
| 12 | Risk engine, 30 s average | 1 | 0.5 |
| 13 | Telegram alerts and policy | 1 | 0.5 |
| 14 | Exit routes, gate actions | 1 | 0.5 |
| 15 | Dashboard, siren | 1 | 1 |
| 16 | Login, roles | 1 | 1 |
| 17 | Logging (Atlas) | 1 | 1 |
| 18 | Reports, CSV | 1 | 1 |
| 19 | Video analysis page | 1 | 1 |
| 20 | India dataset tools | 1 | 0 |
| 21 | India fine-tuned model | 0 | 0 |
| 22 | Stress / performance test | 1 | 0.5 |
| 23 | Deployment (Render / Vercel, plan Phase 4) | 0 | 0 |
| | **Software total** | **20.5 / 23 = 89%** | **13 / 23 = 57%** |
| 24 | Thesis | – | 0 |
| 25 | Demo video | – | 0 |
| 26 | README and results docs up to date | – | 0.5 |
| 27 | IEEE paper | – | 0 |
| 28 | Release (all committed, pushed, tagged v1.0) | – | 0 |
| | **Overall (b)** | | **13.5 / 28 = 48%** |

Equal weights flatter (b): the thesis alone is several weeks of work. If the thesis counted as 3
parts, (b) would be 13.5 / 30 = 45%. The deck's "over 70% built" used a different, smaller list, so
it cannot be compared with these numbers.

---

## 3. Remaining work, in priority order

Effort is rough, in person-days for one student, and does not include GPU run time unless stated.

### Must do

| # | Task | Why | Effort |
|---|---|---|---|
| 1 | **Evaluate `jhu_ft_best.pth` on the Part A test set (once) and on the 14 Kumbh frames.** Then decide which weights go live. `scripts/kumbh_eval_baseline.py` reads `CSRNET_WEIGHTS` from `.env` and always writes `results/kumbh_eval_baseline.md`, so first add an output option, or the baseline will be overwritten. | This is your only model that improved on the public one. Right now it is unproven where it matters. | 0.5–1 day (about 15 min of GPU) |
| 2 | **Commit the Phase 7 results** (`final_eval.csv`, `train_log.csv`, `jhu_ft_val_subset.txt`, `memory_gate.json`) and the Part A `train_log.csv`. Write a short `results/public_finetune.md`. Push the branch. | Untracked results are lost easily and cannot be cited. | 2–3 hours |
| 3 | **Correct the out-of-date claims** in the deck, README, `results/README.md` and `results/kumbh_check.md` (list in 6.3). | An examiner who compares the slides with the code will find these. | 0.5 day |
| 4 | **Measure alert timing:** (a) the 30 s average delay on a real clip, (b) Telegram delivery time over about 20 test alerts. Write `results/alert_latency.md`. | Plan §4.6 and Q8 promise both numbers. Neither exists. | 1 day |
| 5 | **Calibrate at least one zone and check it with a known count** (plan §4.5, Q6, Q9). For example, film a measured campus area with a counted group, then run `tools.calibrate_zone` and `tools.calibration_report --run`. | Without it, every persons/m² value and risk level is a guess. | 1–2 days, plus filming |
| 6 | **Measure the false-alarm rate** on 30 minutes or more of normal crowd footage. | Plan §8 target: below 5%. Q3 promises it. | 1 day |
| 7 | **Re-run the stress test** with the current settings (YOLO on, CSRNet 1280 px vs 960 px, public or fine-tuned weights, real clips). Set `INFER_MAX_WIDTH` from the result. | The "4 cameras" claim comes from an older setup. | 0.5 day (about 1 h of GPU) |
| 8 | **India fine-tuning, smallest credible version:** videos from at least 3 locations, 60–100 annotated frames, at least 2 locations held out for testing, before/after table. If the team cannot do this by January, agree a reduced claim with the guide now. | It is the plan's stated research novelty (§1, Q5). Nothing has started. | 2–4 weeks for the team; annotation takes most of it |
| 9 | **Write the thesis** (7 chapters, plan §9). Start now with Chapters 3–4 (design, implementation), which the code already supports. | Nothing written yet. | 4–6 weeks |
| 10 | **Record the 90-second demo video** (plan Phase 5). | Required deliverable. | 1 day |

### Should do

| # | Task | Effort |
|---|---|---|
| 11 | Decide on the speed-surge trigger: test it on dense footage, then switch it on or leave it off and say why. | 2–3 days |
| 12 | Send Telegram alerts off the inference loop, so a slow send cannot delay a zone's update. | 2–3 hours |
| 13 | Replace the schematic exit graph with real Ramkund walkways (for example from OpenStreetMap), and time Dijkstra (plan target: under 500 ms). | 1–2 days |
| 14 | Point-annotate 2–3 dense Kumbh frames (for example frame 03), so dense-crowd counting is tested at all. | 2–3 days |
| 15 | Plot `results/train_log.csv` (`scripts/plot_training.py`) and explain the Part A result. | 0.5 day |
| 16 | Run the Docker stack once (needs a machine with WSL 2), or drop Docker from the claims. | 1 day |
| 17 | Fix the broken last line of README.md, then tag v1.0 at submission. | 30 min |

### Optional

| # | Task | Effort |
|---|---|---|
| 18 | Deploy the API to Render and the frontend to Vercel (plan Phase 4; the model cannot run there). | 1 day |
| 19 | IEEE paper (slide 14 says IEEE Access, March 2027) and copyright filing. | 1–2 weeks |
| 20 | Fill `notebooks/` (plan §11 lists 3 notebooks). | 1 day |
| 21 | Store-test against a throwaway Atlas database (`TEST_MONGODB_URI`). | 30 min |
| 22 | Hand-check scene-cut and camera-motion flags on one real clip. | 0.5 day |

---

## 4. Top 5 viva risks, and how to fix each

| # | What the examiner may ask | Why it is a risk | Fix |
|---|---|---|---|
| 1 | "Does your model actually count Kumbh crowds?" | The hybrid error on the 14 frames is 45%, and 89% on aerial views. The frames hold small regions (about 30 heads each), and the one dense frame was left out. The annotators differ by 23%. There is no India fine-tuning. | Do must-do 1 and 8. Present the numbers per shot type, with the limits stated. Add a few dense frames (should-do 14). |
| 2 | "Did you train the model yourselves?" | The live model is the authors' public model. Our Part A training stopped at a validation MAE of 144. The fine-tuned JHU model is untested on Part A and Kumbh. | Say clearly what was trained and what was reused. Show `jhu_ft_best.pth`'s JHU test gain (116.8 → 97.2 at 1024 px) and its Part A and Kumbh results once measured (must-do 1). Explain the 144 with the training curve (should-do 15). |
| 3 | "Does turbulence detect panic?" | UMN AUC is 0.594 against a target of above 0.80, and about chance once clip position is controlled for. Turbulence is still in the risk formula, while the surge rule that worked better is switched off. | Present it as a measured negative result. Show the surge results (9 of 11 caught on UMN) and say why surge is off (only tested on sparse, staged UMN). Do should-do 11 if time allows. |
| 4 | "Where does 6 persons/m² come from, and why does your demo zone turn RED?" | No zone is calibrated, and the areas are guesses. The demo reaches RED only by adding a test video with a very small area (README demo script). The false-alarm rate and k were never measured or tuned. | Do must-do 5 and 6. In the demo, say aloud that the RED zone is a test video with a chosen area. |
| 5 | "How fast is an alert?" | The plan promises "under 5 seconds", but nothing is measured. The 30 s average adds up to 28 s, and it can hide a 10-second surge completely (see 6.2). The slides still promise SMS, which was removed. | Do must-do 4 and give two numbers: the averaging delay and the delivery delay. Correct the SMS claim. Explain why the 30 s average is there (it prevents false alarms) and what the surge rule is for. |

---

## 5. Test results (run during this review)

| Suite | Test files | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| Backend (pytest) | 39 | **426** | **0** | 1 | 4.6 min |
| Dashboard (Vitest) | 19 | **107** | **0** | 0 | 21 s |

**How they were run safely:**

- **Backend:** one process per test file, on the CPU. This is the method of
  `scripts/test_low_memory.ps1`, but with the logs in a temporary folder outside the project. The
  script itself writes into `results/public_finetune/tests/` and would have overwritten the 2 Nov logs.
- **No real alerts, no live database:** for the run, `ALERT_CHANNEL=console`, the Telegram token and
  chat id were blank, and `MONGODB_URI` was blank (in-memory storage). The code does the same: the tests
  use a fake alert channel (`tests/fakes.py`), a mocked HTTP connection for Telegram, and mongomock for
  the database.
- **Nothing changed:** afterwards, the only project file newer than the start of the run was this
  report, and `git status` was otherwise unchanged.
- **Skipped:** `tests/test_store.py:151`, the test against a real MongoDB. It needs `TEST_MONGODB_URI`.
- **Warnings:** a Starlette deprecation warning about httpx (harmless), and the OpenH264 message
  described in 6.3.
- Free commit memory stayed between 1.9 and 2.9 GB during the run.

---

## 6. Details

### 6.1 Has `jhu_ft_best.pth` been evaluated on Part A and the Kumbh frames?

**No, on neither.**

- `results/public_finetune/final_eval.csv` has only JHU-CROWD++ val (500) and test (1,600) rows, for
  `best` and `published`.
- The only mention of `jhu_ft_best` in the repository is a comment in `scripts/public_finetune.ps1`.
  No results file names it.
- `results/kumbh_eval_baseline.md` and `kumbh_eval_tiling.md` (13 Oct) were made with the public Part A
  weights, as their notes say. They also date from before the fine-tune ran (2 Nov).
- `.env` still points `CSRNET_WEIGHTS` at `backend/ml/weights/public/csrnet_partA_public.pth`.

- The checkpoint's own provenance record (read with `python -m tools.inspect_weights
  ml\weights\jhu_ft_best.pth`) says `source: trained_here`, `dataset: jhu_1024`,
  `init: csrnet_partA_public.pth`, `trained: 2026-11-02` and **`test_mae: null`**. The backend would
  accept it as live weights, but no test result of any kind is recorded in it yet.

What it would take: run `scripts\report_csrnet.py --weights backend\ml\weights\jhu_ft_best.pth
--out <new folder> --record-provenance` once on the 182 Part A test images. For the Kumbh frames,
point the scripts at these weights without overwriting the public-weights baseline: they read
`CSRNET_WEIGHTS` from `.env` and write fixed file names in `results\`.

### 6.2 What the 30 s average does to alert timing

The risk level comes from the mean of the last 15 readings (one every 2 s): `RollingWindow` in
`backend/app/risk_engine.py`. I fed the real `RiskEngine` class synthetic pressure steps from a steady
baseline of 1.0, one reading every 2 s. This is a calculation from the code, not a measurement on
video. A scratch script did it outside the project, and nothing in the project was changed.

| Pressure jumps from 1.0 to | Level it should be | Smoothed level reaches | Readings needed | Seconds after the first high reading |
|---|---|---|---|---|
| 4.2 | ORANGE | ORANGE | 15 | 28 |
| 5.0 | ORANGE | ORANGE | 12 | 22 |
| 6.2 | RED | RED | 15 | 28 |
| 7.0 | RED | RED | 13 | 24 |
| 9.0 | RED | RED | 10 | 18 |
| 12.0 | RED | RED | 7 | 12 |
| 20.0 | RED | RED | 4 | 6 |

Short surges are hidden. A spike to pressure 7 (RED) lasting 5 readings (10 s) shows only YELLOW, and
one lasting 2 readings (4 s) stays GREEN. Even a spike to 20 needs 5 readings to show RED.

Add to these: up to 2 s until the next burst, the cycle time (0.4–0.84 s in the 10-minute run), and
the Telegram send time (not measured). The UMN study found the same effect from the other side: with
the live 30 s average, surge caught 4 of 11 panics; reading by reading it caught 9 of 11
(`results/umn_speed_surge.md`).

### 6.3 Plan, slides and README against the real code

| Claim | Where | What the code or results show |
|---|---|---|
| "Twilio SMS (awaiting DLT registration)", "Telegram / SMS notifications", "SMS once DLT clears" | Slides 4, 5, 13, 14 | Twilio was removed. `sms` is rejected as a channel (`alert_dispatcher.py:102`). Only console and Telegram exist. |
| "4 cameras processed within the 2 s cycle (mean 1.07 s, p95 1.19 s)" | Slide 10 | True only for CSRNet at 960 px, with untrained weights, on a synthetic clip, before YOLO was added (`results/stress_test.md`, 8 Oct). `.env` runs CSRNet at 1280 px plus YOLO; at 1280 px only 2 cameras fit. |
| "373 automated tests passing: 271 backend, 102 dashboard" | Slide 10 | Out of date: today 426 backend + 107 dashboard = 533 tests pass (section 5). |
| "Finish training our own CSRNet and beat MAE 71.8 (paused at epoch 73)" | Slide 14 | It resumed and stopped at epoch 134 with a best validation MAE of 144.4. It did not beat 71.8. |
| "4 Risk assessment: ✓ Done" | Slide 11 | The code is done. Delay, false-alarm rate, k and thresholds are not measured or validated. |
| "Annotate 100–150 Indian frames in CVAT and fine-tune" | Slide 13; plan §5.3 | No Indian frames collected or annotated. |
| "Public CSRNet weights undercount Kumbh drone shots of thousands (69–306)" | Slide 10 | "Thousands" is an eye estimate. `results/kumbh_check.md` says it is not an accuracy measurement. |
| "pressure = density × velocity_variance (Helbing et al. 2007 formula)" | Plan §3 Layer 2, §4.3 | The code uses `density × (1 + 0.5 × turbulence)` and correctly calls it "inspired by" Helbing (`risk_engine.py` docstring). |
| "Turbulence = variance of flow directions" | Plan §4.2 | The code uses `1 − |mean v|² / mean |v|²` per block (README Method notes). This is a sensible change, but it differs from the plan. |
| CSRNet cited as ECCV | Plan Q1, §9 | It is CVPR 2018. The README and deck have it right. |
| PostgreSQL + PostGIS + Alembic | Plan §2.4 | Replaced by MongoDB Atlas (`app/store.py`). |
| React + Leaflet with a GeoJSON floor plan | Plan §2.5, §3 | An SVG schematic map labelled "not to scale" (`frontend/src/cc/GhatMap.jsx`, `config/site_map.json`). |
| pytorch-grad-cam | Plan §2.2 | Grad-CAM written by hand (`backend/ml/gradcam.py`). The README explains why. |
| UCF-QNRF dataset | Plan §5.2; README "Datasets" | Not downloaded. JHU-CROWD++ was used instead (`data/processed/jhu*`). |
| "detection → SMS → exit route in under 5 seconds" | Plan §1, §8 | Not measured, and there is no SMS. |
| Render/Vercel deployment, full Docker Compose test, v1.0 tag, notebooks | Plan §2.6, Phase 6, §11 | None done. |
| Phase table: training, test-set evaluation and UMN "wait for the data" | README "Phases" | UMN was done on 13 Oct, and Part A training finished (val 144). |
| "Status (9 Oct)": CSRNet is training, UMN waits for data; `turbulence_roc.*` and `public_finetune/*` listed as "waiting" | `results/README.md` | Out of date. UMN results are in `umn_validation.md` (not `turbulence_roc.*`). The fine-tune files exist. |
| "not yet evaluated on this machine", "the dataset is not on this machine" | `results/kumbh_check.md` | Out of date: the public weights were evaluated on Part A afterwards (71.8). |
| "python -m pytest # all tests should pass" | README Quick start | On this laptop a single pytest process can run out of memory; `scripts/test_low_memory.ps1` exists for that reason. |
| "an annotated H.264 MP4" | README "Video analysis" | On this machine OpenCV cannot load OpenH264 (seen in today's test run), so the export falls back to `mp4v` (`backend/app/video_analysis.py:319`), which many browsers will not play inline. |

### 6.4 Other claims an examiner could challenge

- **"Real-time on 8 cameras" (plan Phase 5):** 8 cameras missed the 2 s cycle in every stress-test setup.
- **"Research gap: most published systems stop at detection"** (slide 8): there is no citation. Find 3–5
  papers or systems before you say it.
- **The 0.3 / 0.6 turbulence bands:** UMN gives no support for them (`results/umn_validation.md`,
  "The bands vs the data"). They only change the dashboard label, not the risk.
- **The hybrid "agree" rule:** in the aerial clip's river shots it sets the count to 0, although CSRNet
  sees 55–59 people (README, "Person detection").
- **JHU numbers:** these are at 1024 px, so do not put them next to full-resolution numbers from papers
  without saying so. Quote the test split, not val (val overlaps the checkpoint choice).
- **The 23% disagreement between annotators** limits how precise the Kumbh error figures can be.
- **Licences:** JHU-CROWD++ and ShanghaiTech are for non-commercial academic use. The news clips
  (News9, PTI) have no recorded source URLs in `data/india_dataset/sources.csv`. Fill these in before
  any figure from them goes into the thesis.

### 6.5 What I could not verify

- **Telegram delivery to a real phone:** the slides say it works, but there is no log or screenshot in
  the repository. The tests use a mocked connection.
- **That the Docker / MediaMTX path never ran:** there is no evidence that it did. The README says it
  needs WSL 2.
- **Browser behaviour after 9 Oct:** the screenshots and browser logs in `results/ui` and `results/qa`
  are from 9 Oct. Later UI changes (the surge indicator, 13 Oct) have no browser evidence in the repo.
- **The real-Atlas store test** was skipped, because it needs `TEST_MONGODB_URI`.
- **Whether the 14-frame ground truth is right:** the evaluation depends on two people's counts, and I
  did not recount them.
