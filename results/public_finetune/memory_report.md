# Why JHU fine-tuning ran out of memory, and how it now fits

Measured on the project laptop: 7.6 GB of RAM, RTX 2050 with 4 GB of VRAM, Windows 11.

**Status:** the real epoch that decides whether the overnight run may start has not been run yet. See the last section.

## The cause: system commit, not VRAM and not a leak

On Windows an allocation fails when the system's *commit* is used up. The commit limit is RAM plus page files, whatever
RAM or VRAM looks free. The first overnight run crashed 21 times, always for this reason, under many different messages:

| When | Error | Where |
|---|---|---|
| Startup | `DefaultCPUAllocator: not enough memory: 2359296 bytes` | loading the model, before any data |
| First training step | `CUDA out of memory: 144 MiB`, with 2.84 GiB of VRAM free | conv layer |
| First training step | `bad allocation`, `GET was unable to find an engine`, `CUDA error: unknown error` | conv layer |
| Validation | numpy `Unable to allocate 30.6 MiB`, OpenCV `Insufficient memory` | loading an image |

The evidence:

- **Windows' own diagnostics (event 2004) fired at the crash times.** At 17:42:58: "low virtual memory: python.exe 4.96 GB,
  python.exe 1.2 GB, claude.exe 0.5 GB". Windows also warned that "memory requests for some applications may be denied".
- **Reproduced without any of the training code.** One convolution on random data failed with `bad allocation` and 3 GB
  of VRAM free when commit was short.
- **VRAM is charged to commit about 1:1.** Reserving 1,026 MB of VRAM added 988 MB of private bytes, and
  `torch.cuda.empty_cache()` gave back 833 MB. This is why large validation images hurt so much.

The page file set the limit. A system-managed page file on C: reached 19.76 GB when training started and left C: with
0.3 GB free. Moved off C:, the limit fell to 13.8 GB: the system-managed D: file stayed at 1,875 MB through an hour of
crashes, and a fixed-size one on D: was never created, even after two restarts. Other programs held most of the limit:
with no training running, 11.8 GB was already committed.

**No leak was found by reading the code:** `preds`, `gts` and `losses` hold plain numbers, not tensors. Two wasteful things
were found and fixed. On resume, the checkpoint's CPU copy of the model and optimiser (195 MB) stayed in memory for the
whole run, and `--init` loaded 65 MB of weights that were then overwritten. The real epoch's memory log will confirm
this by measurement.

## What one training process costs

Private bytes, measured layer by layer:

| Layer | Before | After |
|---|---|---|
| numpy (OpenBLAS thread buffers on 12 threads) | 363 MB | 10 MB (`OPENBLAS_NUM_THREADS=1`) |
| torch | 724 MB | 724 MB |
| CUDA context and model | about 320 MB | about 320 MB |
| One loader worker | 1,200 MB | none (`workers=0`) |
| A data-preparation worker | about 750 MB | 65 MB (no longer loads PyTorch) |

## What changed

| | First run | Now |
|---|---|---|
| Image size, training and evaluation | longest side up to 2048 px | up to 1024 px (`data/processed/jhu_1024`; every density map still sums to its count) |
| Training | batch 8 x 384 px, 1 worker | batch 8 x 256 px, no workers |
| Scored each epoch | all 500 val images | the same random 200 val images (seed 42) |
| Full val and test | not planned in the run | once at the end, best checkpoint and published weights |
| Before validation | cache emptied | also garbage collection and gradients dropped; largest image first, so VRAM does not fragment |
| An image that does not fit | crash | runs in 512 px tiles, and the run reports how many images needed them |
| A data load or training step that runs out | crash | memory released, then retried |
| Crash limit | 20 of anything | 3 identical (all memory errors count as one), or 6 of any kind, with no epoch finished in between |
| On a crash | traceback only | cause plus free RAM, commit and VRAM, in `crashes.log` |
| Starting the run | checked free disk | needs a passed memory test and enough commit free |

The epoch-0 score is the published weights under exactly these settings, so the comparison is fair. Scores from the first
run (MAE 82.56 on all of val at 2048 px) are not comparable and are kept in `results/raw/public_finetune_2048px/`.

## The memory rule, and what is still to do

The overnight run starts only if one real epoch and validation keep peak commit at least 1.5 GB below the limit. A
background thread samples twice a second, so a brief peak between log rows still counts.

```
powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -TestOneEpoch
```

This needs mains power and about 3.5 GB of commit free (an estimated 2 GB for the run plus the margin). The 2 GB, and
whether batch 8 x 256 px fits, are estimates until this has run.
