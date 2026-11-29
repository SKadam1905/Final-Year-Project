"""Train CSRNet on processed datasets (plan §4.1).

    # ShanghaiTech Part A, starting from ImageNet VGG-16 (fits a 4 GB GPU with AMP)
    python -m ml.train_csrnet --data ../data/processed/shanghaitech_a --name parta

    # Fine-tune the Part A model on the India dataset
    python -m ml.train_csrnet --data ../data/processed/india --init ml/weights/parta_best.pth \
        --name india_ft --epochs 60 --lr 1e-6

    # Continue an interrupted run
    python -m ml.train_csrnet --data ../data/processed/shanghaitech_a --name parta --resume

    # Fine-tune the published Part A weights on JHU-CROWD++ (scripts/public_finetune.ps1 runs this overnight)
    python -m ml.train_csrnet --data ../data/processed/jhu --init ml/weights/public/csrnet_partA_public.pth \
        --name jhu_ft --lr 2e-6 --min-lr 5e-7 --patience 5 --baseline-val --early-stop 20 --workers 1 --val-workers 0

Model selection uses the `val` split (carved out of train by ml.prepare_dataset), never
`test`, so the test MAE reported by ml.evaluate is a genuinely held-out number.
Outputs in --out: <name>_best.pth, <name>_last.pth (resumable) and <name>_log.csv.
With --baseline-val the --init weights are scored on `val` first (log row "epoch 0") and are the MAE
to beat: if no epoch beats them, <name>_best.pth is simply the --init weights. The kumbh_eval frames
are the final test of every model, so training refuses any dataset that contains them.

Memory (see ml.memory_report: on Windows an allocation fails when the system's commit runs out, and VRAM
counts towards it): memory is released before and after validation, images are validated largest first so
torch's VRAM cache is not fragmented, --val-max-side caps their size, --release-workers drops the loader
worker while validating, and an image that still does not fit runs in tiles. A training step or a data load
that runs out is retried once memory has been released. --memory-log and --crash-file record what happened.

--val-subset scores every epoch on the same fixed random subset of `val`. --final-eval then runs once, when
training has finished: the best checkpoint (and the --init weights, for a fair comparison) on all of `val`
and `test`. Nothing during training ever sees `test`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import random
import sys
import time
from pathlib import Path

# Before numpy loads. On this 12-thread CPU OpenBLAS commits 363 MB per process for its thread buffers, 10 MB
# with one thread (measured); nothing here does linear algebra on the CPU, so that is commit for nothing.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from app.config import DATA_DIR, WEIGHTS_DIR  # noqa: E402
from app.csrnet_model import CSRNet, extract_state_dict, resolve_device  # noqa: E402
from ml.dataset_index import choose_subset, read_index  # noqa: E402
from ml.datasets import CrowdDataset, capped_size  # noqa: E402
from ml.memory_report import MemoryLog, describe, release_memory, report_crash, retry_on_memory, snapshot  # noqa: E402
from ml.tiled_forward import forward_density  # noqa: E402

EVAL_DIR = DATA_DIR / "eval"  # data/eval/frames/kumbh_eval: scored on, never trained on
EXIT_DO_NOT_RETRY = 3  # for scripts/train_loop.ps1: restarting would fail the same way
MEMORY_LOG_EVERY = 50  # steps or images between rows of --memory-log
COMPARABLE = {"val_max_side": 0, "val_subset": 0, "val_subset_seed": 42}  # validation settings and their defaults:
# a score measured under other values cannot be compared, so a run cannot resume across a change
FINAL_FIELDS = ["model", "split", "images", "mae", "rmse", "mean_true_count", "mean_predicted_count", "images_tiled", "seconds"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, action="append", required=True, help="processed dataset folder (repeatable)")
    p.add_argument("--name", default="csrnet", help="prefix for checkpoint and log files")
    p.add_argument("--out", type=Path, default=WEIGHTS_DIR)
    p.add_argument("--log", type=Path, help="per-epoch CSV log (default: <out>/<name>_log.csv)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=384, help="training crop size (multiple of 8)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10, help="epochs without val improvement before halving the LR")
    p.add_argument("--min-lr", type=float, default=0.0, help="the learning rate is never halved below this")
    p.add_argument("--freeze-frontend-epochs", type=int, default=0, help="keep VGG-16 frozen for the first N epochs")
    p.add_argument("--init", type=Path, help="start from these weights, e.g. the Part A model for fine-tuning")
    p.add_argument("--baseline-val", action="store_true",
                   help="with --init: score the starting weights on val first; epochs must beat that MAE")
    p.add_argument("--resume", action="store_true", help="continue from <out>/<name>_last.pth")
    p.add_argument("--early-stop", type=int, default=0,
                   help="stop when the validation MAE has not improved for this many epochs (0 = never)")
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--val-workers", type=int, help="loader workers for validation (default: --workers); "
                                                   "0 saves a process's memory on low-RAM machines")
    p.add_argument("--no-pin-memory", action="store_true",
                   help="do not page-lock batches in RAM (use on low-memory machines: it saves RAM, costs little)")
    p.add_argument("--release-workers", action="store_true",
                   help="shut the training loader's worker down during validation; it restarts each epoch, which frees "
                        "about 0.75 GB of commit for validation at the cost of a few seconds")
    p.add_argument("--val-max-side", type=int, default=0,
                   help="limit the longest side of validation images (0 = no limit); density maps are rescaled so the "
                        "counts are unchanged. Scores at different limits are not comparable, so a run cannot resume with another")
    p.add_argument("--val-subset", type=int, default=0,
                   help="score each epoch on this many validation images, always the same ones (0 = all)")
    p.add_argument("--val-subset-seed", type=int, default=42, help="which images --val-subset picks")
    p.add_argument("--final-eval", type=Path,
                   help="CSV: once training has finished, the best checkpoint and the --init weights on all of val and test")
    p.add_argument("--memory-log", type=Path, help="CSV of RAM, commit and VRAM through the run")
    p.add_argument("--crash-file", type=Path, help="on a crash: its cause and the memory at that moment")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # tests: skip VGG download
    p.add_argument("--max-steps", type=int, help=argparse.SUPPRESS)  # tests: cap steps per epoch
    return p.parse_args(argv)


def reject_evaluation_frames(samples) -> None:
    """The kumbh_eval frames must stay unseen by every model, whatever dataset they are copied into."""
    eval_dir = EVAL_DIR.resolve()
    leaked = [s.id for s in samples if "kumbh_eval" in s.id or "kumbh_eval" in Path(s.image).as_posix()
              or Path(s.image).resolve().is_relative_to(eval_dir)]
    if leaked:
        raise SystemExit(f"refusing to train: {len(leaked)} sample(s) come from the evaluation frames, "
                         f"e.g. {leaked[0]}")


def train_step(model, images, targets, optimizer, scaler, device, amp: bool) -> float:
    """One optimiser step. Nothing changes the weights until scaler.step, so it can be repeated if memory runs out."""
    optimizer.zero_grad(set_to_none=True)
    images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        preds = model(images)
    loss = F.mse_loss(preds.float(), targets, reduction="sum") / images.shape[0]
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def train_one_epoch(model, loader, optimizer, scaler, device, amp: bool, max_steps: int | None = None,
                    on_step=None) -> float:
    """Mean per-image loss: sum of squared density errors, as in the CSRNet paper."""
    model.train()
    total, seen = 0.0, 0
    for step, (images, targets, _) in enumerate(loader, 1):
        batch_loss = retry_on_memory(lambda: train_step(model, images, targets, optimizer, scaler, device, amp), attempts=2)
        total += batch_loss * images.shape[0]
        seen += images.shape[0]
        if on_step:
            on_step(step)
        if max_steps and step >= max_steps:
            break
    return total / max(seen, 1)


@torch.inference_mode()
def evaluate_counts(model, loader, device, amp: bool, on_image=None) -> dict:
    """Over full images (batch 1): mae, rmse, loss (per-image sum of squared density errors,
    the training loss), the predicted and true counts, and how many images needed tiles."""
    model.eval()
    preds, gts, losses = [], [], []
    tiled = 0
    for index, (images, targets, counts) in enumerate(loader, 1):
        out, used_tiles = forward_density(model, images, device, amp)
        tiled += used_tiles
        losses.append(F.mse_loss(out, targets, reduction="sum").item() / images.shape[0])
        preds.extend(out.sum(dim=(1, 2, 3)).tolist())
        gts.extend(counts.tolist())
        del images, targets, out  # not held while the next image loads
        if on_image:
            on_image(index)
    errors = np.asarray(preds) - np.asarray(gts)
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt((errors**2).mean())),
            "loss": float(np.mean(losses)), "preds": preds, "gts": gts, "tiled": tiled}


def save_atomic(obj: dict, path: Path) -> None:
    """Write a checkpoint to a temporary file, then rename it: an interrupted save leaves the
    previous checkpoint intact, so resuming always works."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def provenance(args: argparse.Namespace, epoch: int, val: dict) -> dict:
    """Where the weights came from, stored inside the checkpoint (tools.inspect_weights shows it).
    test_mae/test_rmse stay empty until the one evaluation on the held-out test set fills them."""
    return {
        "source": "trained_here",
        "dataset": ", ".join(Path(d).name for d in args.data),
        "init": Path(args.init).name if args.init else "ImageNet VGG-16 front end",
        "trained": time.strftime("%Y-%m-%d"),
        "epochs": epoch,
        "val_mae": round(val["mae"], 3),
        "val_rmse": round(val["rmse"], 3),
        "val_subset": args.val_subset or None,
        "test_mae": None,
        "test_rmse": None,
    }


def _jsonable(args: argparse.Namespace) -> dict:
    def conv(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, list):
            return [conv(x) for x in v]
        return v

    return {k: conv(v) for k, v in vars(args).items()}


def final_evaluation(args: argparse.Namespace, model, device, amp: bool, memory: MemoryLog, stage, best_path: Path) -> None:
    """Once, when training has finished: every model on all of val and test. It stays once: the result file exists."""
    if not args.final_eval or args.final_eval.exists():
        return
    rows = []
    for name, path in [("best", best_path)] + ([("published", args.init)] if args.init else []):
        model.load_state_dict(extract_state_dict(torch.load(path, map_location="cpu", weights_only=True)))
        for split in ("val", "test"):
            samples = [s for root in args.data for s in read_index(root, [split])]
            if not samples:
                continue
            reject_evaluation_frames(samples)
            samples.sort(key=lambda s: -np.prod(capped_size(s.width, s.height, args.val_max_side)))
            loader = DataLoader(CrowdDataset(samples, train=False, max_side=args.val_max_side), batch_size=1, num_workers=0)
            stage.name = f"final evaluation {name} {split}"
            release_memory()
            memory.start_phase(stage.name)
            started = time.perf_counter()
            result = evaluate_counts(model, loader, device, amp, on_image=lambda i: memory.row(
                stage.name, i) if i % MEMORY_LOG_EVERY == 0 else None)
            rows.append({"model": name, "split": split, "images": len(samples), "mae": round(result["mae"], 2),
                         "rmse": round(result["rmse"], 2), "mean_true_count": round(float(np.mean(result["gts"])), 1),
                         "mean_predicted_count": round(float(np.mean(result["preds"])), 1),
                         "images_tiled": result["tiled"], "seconds": round(time.perf_counter() - started)})
            print(f"final evaluation: {rows[-1]}", flush=True)
    args.final_eval.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.final_eval.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, args.final_eval)


class Stage:
    """What the run is doing, for the crash report."""

    name = "startup"


def main(argv=None) -> None:
    args = parse_args(argv)
    stage = Stage()
    memory = MemoryLog(args.memory_log)
    try:
        run(args, stage, memory)
    except Exception as exc:  # noqa: BLE001  (reported, then raised as before)
        memory.row(f"crash during {stage.name}")
        report_crash(args.crash_file, stage.name, exc)
        raise
    finally:
        memory.close()


def run(args: argparse.Namespace, stage: Stage, memory: MemoryLog) -> None:
    memory.row("start")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    amp = device.type == "cuda" and not args.no_amp

    train_samples = [s for root in args.data for s in read_index(root, ["train"])]
    val_samples = [s for root in args.data for s in read_index(root, ["val"])]
    all_val_images = len(val_samples)
    if args.val_subset:
        chosen = choose_subset([s.id for s in val_samples], args.val_subset, args.val_subset_seed)
        val_samples = [s for s in val_samples if s.id in chosen]
    if not train_samples or not val_samples:
        raise SystemExit("need both train and val samples; re-run ml.prepare_dataset with --val-fraction > 0")
    reject_evaluation_frames(train_samples + val_samples)
    if args.baseline_val and not args.init:
        raise SystemExit("--baseline-val needs --init: it scores the starting weights")

    # Largest first: each image then fits inside the VRAM block the one before it left in torch's cache, so the
    # cache stays the size of the largest image instead of fragmenting. Too large an image also shows up at once.
    val_samples.sort(key=lambda s: -np.prod(capped_size(s.width, s.height, args.val_max_side)))

    loader_kwargs = dict(num_workers=args.workers, pin_memory=device.type == "cuda" and not args.no_pin_memory,
                         persistent_workers=args.workers > 0 and not args.release_workers)
    train_loader = DataLoader(CrowdDataset(train_samples, train=True, crop_size=args.crop),
                              batch_size=args.batch_size, shuffle=True,
                              drop_last=len(train_samples) >= args.batch_size, **loader_kwargs)
    val_workers = args.workers if args.val_workers is None else args.val_workers
    val_loader = DataLoader(CrowdDataset(val_samples, train=False, max_side=args.val_max_side), batch_size=1, **{
        **loader_kwargs, "num_workers": val_workers, "persistent_workers": val_workers > 0})

    def validate(epoch_name: str) -> dict:
        """Validate with as much memory free as possible, and log where it went."""
        stage.name = f"validation {epoch_name}"
        optimizer.zero_grad(set_to_none=True)  # gradients would otherwise stay in VRAM throughout
        release_memory()
        memory.start_phase(f"validation {epoch_name}")
        result = evaluate_counts(model, val_loader, device, amp, on_image=lambda i: memory.row(
            f"validation {epoch_name}", i) if i % MEMORY_LOG_EVERY == 0 else None)
        memory.row(f"validation {epoch_name} end", len(val_samples))
        release_memory()
        return result

    model = CSRNet(pretrained_frontend=not (args.no_pretrained or args.init or args.resume))
    if args.init and not args.resume:  # resuming loads its own weights
        model.load_state_dict(extract_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.patience,
                                                           min_lr=args.min_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    args.out.mkdir(parents=True, exist_ok=True)
    best_path = args.out / f"{args.name}_best.pth"
    last_path = args.out / f"{args.name}_last.pth"
    log_path = args.log or args.out / f"{args.name}_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.val_subset:  # which images, for the report
        (log_path.parent / f"{args.name}_val_subset.txt").write_text("\n".join(sorted(s.id for s in val_samples)) + "\n")
    start_epoch, best_mae, best_epoch = 1, math.inf, 0
    if args.resume:
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        saved = ckpt.get("args") or {}
        changed = [key for key, default in COMPARABLE.items() if saved.get(key, default) != getattr(args, key)]
        if saved.get("data", [str(d) for d in args.data]) != [str(d) for d in args.data]:
            changed.append("data")
        if changed:
            print(f"{last_path.name} was validated under other settings ({', '.join(changed)}): their scores are not "
                  f"comparable. Keep the old settings, or move the {args.name} checkpoints and log away to start again "
                  "from epoch 0.", flush=True)
            sys.exit(EXIT_DO_NOT_RETRY)
        done_epoch, done_best = ckpt["epoch"], ckpt.get("best_epoch", ckpt["epoch"])
        # Finished under the current settings? (Re-checked, so a run can be extended with more epochs.)
        if done_epoch >= args.epochs or (args.early_stop and done_epoch - done_best >= args.early_stop):
            print(f"training already finished: {ckpt.get('finished') or f'epoch {done_epoch} of {args.epochs}'}")
            del ckpt
            final_evaluation(args, model, device, amp, memory, stage, best_path)
            return
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_mae = ckpt["epoch"] + 1, ckpt["best_mae"]
        best_epoch = ckpt.get("best_epoch", ckpt["epoch"])
        del ckpt  # its copy of the model and optimiser (195 MB) would otherwise stay in RAM for the whole run
        gc.collect()

    print(f"train {len(train_samples)} | val {len(val_samples)} of {all_val_images} images | device {device} | amp {amp} | "
          f"batch {args.batch_size} x {args.crop} px crops"
          + (f" | validation limited to {args.val_max_side} px" if args.val_max_side else "") + f" | {describe(snapshot())}",
          flush=True)
    memory.row("ready")
    new_log = not (args.resume and log_path.exists())
    epoch_seconds = []
    with open(log_path, "w" if new_log else "a", newline="") as log_file:
        log = csv.writer(log_file)
        if new_log:
            log.writerow(["epoch", "train_loss", "val_loss", "val_mae", "val_rmse", "lr", "seconds"])
        if args.baseline_val and not args.resume:
            started = time.perf_counter()
            base = validate("baseline")
            best_mae, best_epoch = base["mae"], 0
            save_atomic({"model": model.state_dict(), "epoch": 0, "val_mae": base["mae"], "val_rmse": base["rmse"],
                         "args": _jsonable(args), "provenance": provenance(args, 0, base)}, best_path)
            log.writerow([0, "nan", f"{base['loss']:.6f}", f"{base['mae']:.4f}", f"{base['rmse']:.4f}",
                          f"{optimizer.param_groups[0]['lr']:.3e}", f"{time.perf_counter() - started:.1f}"])
            log_file.flush()
            print(f"starting weights on val: MAE {base['mae']:.2f}  RMSE {base['rmse']:.2f}"
                  + (f"  ({base['tiled']} images needed tiles)" if base.get("tiled") else ""), flush=True)
        for epoch in range(start_epoch, args.epochs + 1):
            model.set_frontend_trainable(epoch > args.freeze_frontend_epochs)
            started = time.perf_counter()
            stage.name = f"training epoch {epoch}"
            memory.start_phase(f"training epoch {epoch}")
            loss = train_one_epoch(model, train_loader, optimizer, scaler, device, amp, args.max_steps,
                                   on_step=lambda s: memory.row(f"training epoch {epoch}", s)
                                   if s % MEMORY_LOG_EVERY == 0 else None)
            memory.row(f"training epoch {epoch} end")
            val = {"loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "tiled": 0}
            if epoch % args.val_every == 0 or epoch == args.epochs:
                val = validate(f"epoch {epoch}")
                stage.name = f"saving epoch {epoch}"
                scheduler.step(val["mae"])
                if val["mae"] < best_mae:
                    best_mae, best_epoch = val["mae"], epoch
                    save_atomic({"model": model.state_dict(), "epoch": epoch, "val_mae": val["mae"],
                                "val_rmse": val["rmse"], "args": _jsonable(args),
                                "provenance": provenance(args, epoch, val)}, best_path)
            seconds = time.perf_counter() - started
            epoch_seconds.append(seconds)
            lr = optimizer.param_groups[0]["lr"]
            log.writerow([epoch, f"{loss:.6f}", f"{val['loss']:.6f}", f"{val['mae']:.4f}", f"{val['rmse']:.4f}",
                          f"{lr:.3e}", f"{seconds:.1f}"])
            log_file.flush()
            remaining = (args.epochs - epoch) * float(np.mean(epoch_seconds))
            finish = time.strftime("%H:%M", time.localtime(time.time() + remaining))
            print(f"epoch {epoch:3d}/{args.epochs}  loss {loss:9.4f}  val loss {val['loss']:9.4f}  "
                  f"MAE {val['mae']:7.2f}  RMSE {val['rmse']:7.2f}  best {best_mae:7.2f}  lr {lr:.1e}  "
                  f"{seconds:5.0f}s  (finish ~{finish})" + (f"  ({val['tiled']} images needed tiles)" if val.get("tiled") else ""),
                  flush=True)
            finished = None
            if args.early_stop and epoch - best_epoch >= args.early_stop:
                finished = (f"early stop at epoch {epoch}: no better validation MAE for {args.early_stop} epochs "
                            f"(best {best_mae:.2f} at epoch {best_epoch})")
            elif epoch == args.epochs:
                finished = f"all {args.epochs} epochs done (best validation MAE {best_mae:.2f} at epoch {best_epoch})"
            save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "best_mae": best_mae, "best_epoch": best_epoch, "finished": finished,
                        "args": _jsonable(args)}, last_path)
            if finished:
                print(finished, flush=True)
                break
    print(f"best val MAE {best_mae:.2f} (epoch {best_epoch}) -> {best_path}")
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()  # its VRAM is not needed for scoring
    final_evaluation(args, model, device, amp, memory, stage, best_path)


if __name__ == "__main__":
    main()
