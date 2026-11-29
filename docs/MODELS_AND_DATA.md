# Models, datasets, training and evaluation

Moved here from the old README (29 Nov 2026), with the later work added: the JHU-CROWD++ fine-tune,
the Kumbh evaluation frames and the UMN validation. Commands were checked against the command-line
options in the code. Results are summarised in the main [README](../README.md#results) and come from
the files in [`results/`](../results/README.md).

Contents: [Models](#models) · [Weights provenance](#weights-provenance) ·
[Hybrid count](#person-detection-and-the-hybrid-count) · [Datasets and licences](#datasets-and-licences) ·
[Preparing data](#preparing-data-and-annotating) · [Training](#training-and-evaluation) ·
[JHU fine-tune](#fine-tuning-on-jhu-crowd) · [Kumbh evaluation](#kumbh-evaluation-frames) ·
[UMN](#umn-turbulence-and-speed-surge) · [India fine-tuning](#india-specific-fine-tuning)

## Models

| Model | File | Status |
|---|---|---|
| CSRNet, the authors' public ShanghaiTech Part A model | `backend/ml/weights/public/csrnet_partA_public.pth` | **Live model.** Part A test MAE 71.8 / RMSE 120.2 (`results/public_pretrained/csrnet_summary.md`) |
| YOLOv8s, COCO-pretrained, person class only | `backend/ml/weights/yolo/yolov8s.pt` | Live, for sparse scenes (hybrid count) |
| CSRNet trained here on Part A | `backend/ml/weights/parta_best.pth` | Not used: best validation MAE 144.4 (`results/train_log.csv`) |
| CSRNet fine-tuned on JHU-CROWD++ (1024 px) | `backend/ml/weights/jhu_ft_best.pth` | Not used yet: JHU test MAE 97.2, **not yet evaluated on Part A or the Kumbh frames** |

Weights files are git-ignored (`*.pth`, `*.pt`).

## Weights provenance

Every weights file says where it came from, in a `provenance` record inside the checkpoint: source
(`trained_here`, `public_pretrained` or `demo`), dataset, epochs, validation MAE, and the test
MAE/RMSE once measured. Show it with:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.inspect_weights ml\weights\public\csrnet_partA_public.pth
```

`/health` (`model`, `model_status`), the dashboard footer and the video report name the active weights.

**No fake numbers.** The backend loads only weights whose provenance says `trained_here` or
`public_pretrained`. Demo weights (`scripts\make_demo.py`) and checkpoints without provenance are
refused unless `DEMO_MODE=1` is set in `.env`. Without valid weights:

- `/health` says `"model_status": "model not loaded"`;
- the dashboard and the Video analysis page say "No trained model: counts unavailable";
- no count, density or risk level is shown, and there is never a fallback number.

Video reports made with demo weights are only served in demo mode. The automated tests use demo and
fake models.

**The live model** is the CSRNet authors' public ShanghaiTech Part A model
(`CSRNET_WEIGHTS=backend/ml/weights/public/csrnet_partA_public.pth`). It was imported with
`tools.import_public_weights`, which lists what the old pickle would construct (only tensors) and checks
all 34 layer names and shapes.

- It was evaluated once on the 182 Part A test images (`scripts\report_csrnet.py --record-provenance`):
  **MAE 71.8, RMSE 120.2**. The paper reports 68.2 / 115.0, and the authors report MAE 66.4. Details
  are in `results\public_pretrained\`.
- On the Kumbh news clips it undercounts dense and aerial scenes badly
  ([results/kumbh_check.md](../results/kumbh_check.md),
  [results/kumbh_eval_baseline.md](../results/kumbh_eval_baseline.md)). Treat its counts there as
  relative until a model adapted to Indian footage is evaluated.

## Person detection and the hybrid count

YOLOv8 (ultralytics, COCO-pretrained, person class only, FP16 on the GPU) runs on the same frame as
CSRNet. A detector is accurate when people are few and fully visible; a density map when they are many
and hide each other. So the count comes from YOLO when the scene has fewer than `HYBRID_THRESHOLD` (60)
people, otherwise from CSRNet. Every reading records which model was used (`count_method`:
`detection` / `density`) and both counts.

Measured on the three demo clips (640x360, 40 frames each, RTX 2050; `results/yolo_benchmark.md`,
command `venv\Scripts\python.exe scripts\yolo_benchmark.py`):

| Model | Median ms / frame | People found per frame (aerial / ghat / Sangam clip) |
|---|---|---|
| CSRNet (public Part A weights) | 102.1 | 122.0 / 91.3 / 96.3 |
| yolov8n | 13.0 | 0.0 / 10.2 / 5.2 |
| yolov8s (used) | 19.3 | 0.0 / 14.3 / 7.5 |
| yolov8m | 43.8 | 0.0 / 11.4 / 6.6 |

yolov8s finds the most people at 640 px for little extra time. At imgsz 1280 it found 0.2 people per
aerial frame (`results/yolo_benchmark_1280.md`). The old README reported live cycles of 0.59–0.70 s
(and a slowest of 1.09 s) with CSRNet and YOLO on three zones. No result file records this, so it is
**not yet verified**. The stress test in `results/stress_test.md` was run before YOLO was added.

YOLO misses small, distant or hidden people: it finds none in the aerial view of a dense crowd. So its
count alone cannot say a scene is sparse.

- With `HYBRID_RULE=agree` (the default), CSRNet must also count fewer than the threshold.
- `HYBRID_RULE=detector` is the original proposal's rule: YOLO alone decides.

Even with `agree`, in the aerial clip's river shots (t = 66–76 s) CSRNet counted 55–59 and YOLO 0, so
the reading became 0. This is a known limitation for far-off views. Over the clip's end card both
counted near zero (CSRNet 2.5–6.7), and there YOLO's 0 is right.

Each camera view is also divided into a `GRID_ROWS` x `GRID_COLS` (3x3) grid.

- The people in each cell come from the detected feet when YOLO counted, otherwise from the density
  map.
- Persons/m² per cell use the calibrated area of the cell, or its share of `area_m2`.
- The densest cell is the **hotspot**, named in alerts (e.g. "top-right of the view").

## Datasets and licences

| Dataset | Used for | Where | Licence / terms |
|---|---|---|---|
| ShanghaiTech Part A (482 images: 300 train, 182 test) and Part B | Training and the Part A test | `data/shanghaitech/`, downloaded through the CSRNet repository's link | The plan lists it as academic use; the dataset's own terms are **not yet verified** here |
| JHU-CROWD++ (official train / val / test) | Fine-tuning and its evaluation | `data/public/jhu/` | Academic and non-commercial use only ([results/PUBLIC_DATASETS.md](../results/PUBLIC_DATASETS.md)) |
| UMN Unusual Crowd Activity (one 7,739-frame video) | Turbulence and speed-surge validation | `data/umn/` | Download link in [data/README.md](../data/README.md); terms **not yet verified** |
| Kumbh news clips (News9, PTI; 2025 Prayagraj) | Demo cameras and the 14-frame counting evaluation | `data/india_dataset/raw_videos/` (git-ignored) | Third-party news footage: not redistributed; source URLs still missing in `data/india_dataset/sources.csv` |
| UCF-QNRF | Planned in the original plan; not downloaded | — | — |

| Model weights | Licence / terms |
|---|---|
| CSRNet public Part A checkpoint (github.com/leeyeehoo/CSRNet-pytorch) | **Not yet verified** |
| YOLOv8 (ultralytics package) | AGPL-3.0, as declared by the installed ultralytics 8.4.174 package's metadata. The terms of the downloaded `yolov8s.pt` weights were **not verified** separately |

Datasets, videos, frames and weights are kept out of git (`.gitignore`). Do not publish raw frames with
identifiable faces: release only density maps and head-point coordinates, and cite every source video.

## Preparing data and annotating

Layout and download links: [data/README.md](../data/README.md). Run from `backend\`:

```powershell
python -m ml.prepare_dataset shanghaitech        # -> data\processed\shanghaitech_a (270 train, 30 val, 182 test)
python -m ml.prepare_dataset qnrf                # long side capped at 2048 px (QNRF not downloaded)
python -m ml.prepare_dataset jhu_1024            # JHU-CROWD++ at 1024 px, as used for fine-tuning

python -m tools.extract_frames ..\data\india_dataset\raw_videos --fps 0.2           # one frame every 5 s
python -m tools.annotate_points ..\data\india_dataset\frames\pandharpur_01          # click each head; saves as you go
python -m tools.cvat_to_points annotations.xml --video pandharpur_01 --label head   # or import from CVAT
python -m ml.prepare_dataset india --test-videos shirdi_01 --val-videos pandharpur_02   # split by whole video
```

`pandharpur_01`, `shirdi_01` and `pandharpur_02` are example names; no such videos exist yet. Record
every video in `data\india_dataset\sources.csv`, because you need these for citations. Checks:
`scripts\check_density_maps.py` (results/density_map_check.md) and `scripts\check_jhu_dataset.py`
(results/jhu_dataset_check.md).

## Training and evaluation

```powershell
# RTX 2050 (4 GB): batch 8, 384 px crops, mixed precision
python -m ml.train_csrnet --data ..\data\processed\shanghaitech_a --name parta

# Or, from the project root: the full run in the background (up to 400 epochs, early stop after 40
# without improvement), resumable, logged to results\train_log.csv
powershell -ExecutionPolicy Bypass -File scripts\train_full.ps1
powershell -ExecutionPolicy Bypass -File scripts\check_training.ps1  # latest epochs, best val MAE, time left
venv\Scripts\python.exe scripts\plot_training.py                                         # results\training_curve.png
venv\Scripts\python.exe scripts\report_csrnet.py --weights backend\ml\weights\parta_best.pth   # results\csrnet_*

# Held-out test set: MAE and RMSE -> ml\results\results.csv + heatmaps\
python -m ml.evaluate --weights ml\weights\parta_best.pth --data ..\data\processed\shanghaitech_a --out ml\results
python -m ml.evaluate --weights ml\weights\parta_best.pth --images ..\data\shanghaitech\part_A_final\test_data\images --out ml\results

# Fine-tune on India frames
python -m ml.train_csrnet --data ..\data\processed\india --init ml\weights\parta_best.pth --name india_ft --epochs 60 --lr 1e-6

# Whole pipeline on one clip, offline: annotated video + CSV
python -m tools.analyze_video ..\data\india_dataset\raw_videos\pandharpur_01.mp4 --weights ml\weights\parta_best.pth --area 150
```

`scripts\train_full.ps1` trains at batch 8 × 384 px with mixed precision, for up to 400 epochs.

- It stops early after 40 epochs without a better validation MAE.
- It resumes after a crash, or when re-run after a reboot.
- Every epoch is logged to `results\train_log.csv`.
- Training is finished when `check_training.ps1` shows `Status: done`; the best checkpoint is then
  `backend\ml\weights\parta_best.pth`.

Part A is prepared as 270 train, 30 validation (taken from the 300 training images) and 182 test.

**Result of our own Part A run:** it stopped early at epoch 134, with its best validation MAE of
**144.4** at epoch 94 (`results/train_log.csv`). The paper's target is 68.2. It was not run on the
test set, because it cannot beat the public weights (71.8). No training curve has been plotted yet.

Evaluate a final model once:

```powershell
venv\Scripts\python.exe scripts\report_csrnet.py --weights backend\ml\weights\parta_best.pth --record-provenance
```

Switch `CSRNET_WEIGHTS` to a new model only if its test MAE beats the public weights (71.8).

Rules:

- Evaluate each final model on its test set once; `--record-provenance` refuses a second time.
- Never choose epochs or settings on the test set. Model selection uses a validation split taken from
  the training set, so the test MAE is genuinely held out.
- Keep datasets and `.pth` files out of git; they are ignored.

The target is the paper's ShanghaiTech Part A result: MAE 68.2, RMSE 115.0. An MAE below 10 is a Part
B number.

## Fine-tuning on JHU-CROWD++

From the project root (details in the header of `scripts\public_finetune.ps1`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -TestOneEpoch  # one real epoch; checks memory
powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1                # the overnight run (or resume it)
powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1          # progress, best val MAE, crashes
powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -Stop          # stop (run it again to resume)
powershell -ExecutionPolicy Bypass -File scripts\public_finetune_tonight.ps1        # all of it unattended
```

**Setup:**

- It starts from the public Part A weights, never from scratch.
- Images are at most 1024 px on the longest side: batch 8 × 256 px crops, learning rate 2e-6 (floor
  5e-7), patience 5, and early stop after 20 epochs without improvement (at most 150 epochs).
- Every epoch is scored on the same 200 validation images (seed 42).
- At the end, the best checkpoint and the published weights run once on all of val and test.

Why memory limited the run on the laptop is explained in
[results/public_finetune/memory_report.md](../results/public_finetune/memory_report.md).

**Result** (run on 2 Nov 2026; `results/public_finetune/final_eval.csv` and `train_log.csv`, not yet
committed): it stopped early after 83 epochs, with its best subset score at epoch 63. On the 1,600 JHU
test images at 1024 px:

| Weights | Test MAE | Test RMSE |
|---|---|---|
| Published Part A weights (starting point) | 116.8 | 481.3 |
| Fine-tuned (`jhu_ft_best.pth`) | 97.2 | 337.2 |

**Read it with care:**

- The val score (500 images) includes the 200 images used to choose the checkpoint, so quote the test
  score.
- Because images were limited to 1024 px, these numbers cannot be compared directly with
  full-resolution results in papers.
- This model is **not yet evaluated** on ShanghaiTech Part A or the Kumbh frames, and the live system
  does not use it.

## Kumbh evaluation frames

A small hand-counted test set: 15 frames (640x360) from the two news clips, 4 aerial, 3 wide, 4 medium
and 4 close. Frame 03 is marked unreadable, so 14 are scored. Two annotators counted heads in a 3x3
grid over each frame's counting region, without model suggestions.

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.make_kumbh_eval                   # extract the frames (data\eval\frames\kumbh_eval)
..\venv\Scripts\python.exe -m tools.count_eval --annotator <name>     # count mode: counts_<name>.csv
cd ..
venv\Scripts\python.exe scripts\kumbh_eval_baseline.py                # results\kumbh_eval_baseline.md
venv\Scripts\python.exe scripts\kumbh_eval_tiling.py                  # results\kumbh_eval_tiling.md
```

Both scripts use the models as set in `.env` (`CSRNET_WEIGHTS` and others) and write fixed file names
in `results\`. Running them with other weights replaces the baseline files, so copy those first. The
frames live in `data/eval/`, outside the India dataset, so they are never trained on.

## UMN: turbulence and speed surge

```powershell
curl.exe -L -o data\umn\Crowd-Activity-All.avi https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi
venv\Scripts\python.exe scripts\umn_labels.py        # data\umn\labels.csv from the video's own caption
venv\Scripts\python.exe scripts\umn_validation.py    # results\umn_validation.md (~10 min, CPU)
venv\Scripts\python.exe scripts\umn_speed_surge.py   # results\umn_speed_surge.md
```

The ground truth is the red "Abnormal Crowd Activity" caption burnt into the video. Results:
[results/umn_validation.md](../results/umn_validation.md) and
[results/umn_speed_surge.md](../results/umn_speed_surge.md).

## India-specific fine-tuning

**Not started:** no Indian videos have been collected or annotated yet. The tooling is built and tested
on synthetic data:

```powershell
cd backend
..\venv\Scripts\python.exe -m tools.india_dataset check        # 1. raw_videos vs sources.csv
..\venv\Scripts\python.exe -m tools.india_dataset frames       # 2. distinct, usable frames per video
..\venv\Scripts\python.exe -m tools.india_dataset crops        # 3. dense crops + contact sheets
..\venv\Scripts\python.exe -m tools.india_dataset preannotate  # 4. suggested head points
..\venv\Scripts\python.exe -m tools.india_dataset batches      # 5. one CVAT task package per annotator
..\venv\Scripts\python.exe -m tools.india_dataset import       # 6. import the CVAT exports and check them
..\venv\Scripts\python.exe -m tools.india_dataset build        # split by video/location, build density maps
cd ..
powershell -ExecutionPolicy Bypass -File scripts\india_finetune.ps1   # before / after on held-out locations
```

Guides: [results/INDIA_FINETUNE.md](../results/INDIA_FINETUNE.md) and
[results/ANNOTATION_GUIDE.md](../results/ANNOTATION_GUIDE.md). The CVAT import has not yet been run on
a real CVAT export.
