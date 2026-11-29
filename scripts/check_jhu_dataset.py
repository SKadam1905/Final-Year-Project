"""Phase 7 step 2: check JHU-CROWD++ after ml.prepare_dataset jhu.

    venv\\Scripts\\python.exe scripts\\check_jhu_dataset.py
    venv\\Scripts\\python.exe scripts\\check_jhu_dataset.py --dataset jhu_1024 --skip-raw

Raw download: every image has labels, the per-image counts agree with the head-level files, and how many
annotated heads fall outside their image. Processed dataset: official splits kept, every density map
sums to its annotated count, no evaluation frame anywhere. Writes:
    results\\<dataset>_dataset_check.csv / .md    per split, and the images with bad annotations
    results\\qa\\<dataset>_density_examples.png    samples for checking by eye (git-ignored: it shows faces)
--skip-raw leaves out the raw download's checks, which do not depend on the prepared size.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import DATA_DIR  # noqa: E402
from app.image_io import read_image  # noqa: E402
from check_density_maps import density_errors  # noqa: E402
from ml.annotations import load_jhu_gt, load_jhu_labels  # noqa: E402
from ml.dataset_index import read_index  # noqa: E402
from report_utils import save_figure, write_table  # noqa: E402

RAW = DATA_DIR / "public" / "jhu"
SPLITS = ("train", "val", "test")
BAD_OVERSHOOT_PX = 50  # a head this far outside its image is an annotation error, not a border rounding


def check_raw(split: str) -> tuple[dict, list[dict]]:
    labels = load_jhu_labels(RAW / split / "image_labels.txt")
    images = {p.stem for p in (RAW / split / "images").glob("*.jpg")}
    gt_files = sorted((RAW / split / "gt").glob("*.txt"))
    stray = sorted(p.name for p in (RAW / split / "images").iterdir() if p.suffix.lower() != ".jpg")
    heads = mismatched = outside = images_outside = empty = 0
    bad = []
    for gt in gt_files:
        points = load_jhu_gt(gt)
        heads += len(points)
        empty += len(points) == 0
        mismatched += labels[gt.stem]["count"] != len(points)
        image_path = RAW / split / "images" / f"{gt.stem}.jpg"
        h, w = read_image(image_path).shape[:2]
        if len(points):
            over = np.maximum.reduce([points[:, 0] - (w - 1), points[:, 1] - (h - 1), -points[:, 0], -points[:, 1]])
            n = int((over > 0).sum())
            outside += n
            images_outside += n > 0
            if over.max() > BAD_OVERSHOOT_PX:
                bad.append({"image": f"{split}/{gt.stem}", "size": f"{w}x{h}", "heads": len(points), "heads_outside": n,
                            "furthest_outside_px": round(float(over.max()))})
    row = {"split": split, "images": len(images), "gt_files": len(gt_files), "labels": len(labels),
           "heads": heads, "count_mismatches": mismatched, "images_with_no_heads": empty,
           "distractors": sum(v["distractor"] for v in labels.values()),
           "heads_outside_image": outside, "images_with_heads_outside": images_outside,
           "stray_files": ", ".join(stray) or "-"}
    return row, bad


def check_processed(processed: Path, split: str) -> dict:
    samples = read_index(processed, [split])
    errors = density_errors(samples)
    worst = max(errors)
    long_sides = np.array([max(s.width, s.height) for s in samples])
    assert all(s.id.startswith(f"{split}_") for s in samples), f"{split}: a sample changed split"
    assert not any("kumbh_eval" in s.id or "kumbh_eval" in s.image.as_posix() for s in samples)
    return {"split": split, "images": len(samples), "heads": int(round(sum(s.count for s in samples))),
            "density_sum": round(sum(e[3] for e in errors), 1), "worst_error_pct": f"{100 * worst[0]:.1e}",
            "worst_image": worst[1], "maps_over_1pct": sum(e[0] > 0.01 for e in errors),
            "longest_side_px": int(long_sides.max()), "mean_size": f"{np.mean([s.width for s in samples]):.0f}x"
                                                                    f"{np.mean([s.height for s in samples]):.0f}"}


def example_figure(processed: Path, bad: list[dict]) -> Path:
    """Sparse, median, dense and empty training images, the largest image, and the worst annotation (val/4282 unless
    the raw check found another)."""
    import matplotlib.pyplot as plt

    samples = read_index(processed)
    train = sorted((s for s in samples if s.split == "train"), key=lambda s: s.count)
    positive = [s for s in train if s.count > 0]
    by_id = {s.id: s for s in samples}
    worst = max(bad, key=lambda b: b["heads_outside"] / b["heads"]) if bad else {"image": "val/4282"}
    picks = [("sparse", positive[len(positive) // 20]), ("median", positive[len(positive) // 2]),
             ("dense", positive[-3]), ("no heads", train[0]),
             ("most pixels", max(samples, key=lambda s: s.width * s.height)),
             ("worst annotation", by_id[worst["image"].replace("/", "_")])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (label, s) in zip(axes.ravel(), picks):
        image = cv2.cvtColor(read_image(s.image), cv2.COLOR_BGR2RGB)
        density = np.load(s.density).astype(np.float32)
        up = cv2.resize(density, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        ax.imshow(image)
        ax.imshow(up, cmap="jet", alpha=0.45)
        ax.set_title(f"{label}: {s.id}, {s.width}x{s.height}\n{s.count:.0f} heads, map sums to {density.sum():.1f}",
                     fontsize=10)
        ax.axis("off")
    fig.suptitle("JHU-CROWD++: ground-truth density maps over their images")
    path = ROOT / "results" / "qa" / f"{processed.name}_density_examples.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, path)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="jhu", help="folder in data/processed")
    p.add_argument("--skip-raw", action="store_true")
    args = p.parse_args()
    processed = DATA_DIR / "processed" / args.dataset
    if args.skip_raw:
        rows = [check_processed(processed, split) for split in SPLITS]
        for row in rows:
            print(row)
        longest = max(r["longest_side_px"] for r in rows)
        write_table(ROOT / "results" / f"{args.dataset}_dataset_check", rows, f"{args.dataset}: density maps against head counts", [
            f"Longest side {longest} px and both sides multiples of 8, with the head points scaled the same way, so every "
            "density map still sums to its annotated count. Official splits kept. The raw download's checks are in "
            "`results/jhu_dataset_check.md`.",
        ])
        print(f"figure -> {example_figure(processed, [])}")
        return
    raw_rows, bad = [], []
    for split in SPLITS:
        row, split_bad = check_raw(split)
        raw_rows.append(row)
        bad += split_bad
        print(row, flush=True)
    processed_rows = [check_processed(processed, split) for split in SPLITS]
    for row in processed_rows:
        print(row)
    bad.sort(key=lambda b: -b["heads_outside"] / b["heads"])
    total_heads = sum(r["heads"] for r in raw_rows)
    total_outside = sum(r["heads_outside_image"] for r in raw_rows)
    write_table(ROOT / "results" / "jhu_dataset_check", processed_rows, "JHU-CROWD++: density maps against head counts", [
        "Long side limited to 2048 px (JHU's own limit) and both sides made multiples of 8, with the head points scaled "
        "the same way. Geometry-adaptive kernels, as for ShanghaiTech Part A, so the targets match what the published "
        "weights were trained on. Official train/val/test splits are kept.",
        "Raw download: " + "; ".join(
            f"{r['split']} {r['images']} images, {r['heads']:,} heads, {r['count_mismatches']} count mismatches, "
            f"{r['images_with_no_heads']} with no heads, {r['distractors']} distractors, "
            f"{r['heads_outside_image']} heads outside the image, stray files: {r['stray_files']}" for r in raw_rows) + ".",
        f"{total_outside} of {total_heads:,} annotated heads ({100 * total_outside / total_heads:.3f}%) lie outside their "
        "image. They keep their place in the count (the official counts include them) and are moved to the nearest edge "
        "in the density map.",
        f"{len(bad)} images have a head more than {BAD_OVERSHOOT_PX} px outside: annotation errors in the dataset, left "
        "as published. Validation and test scores compare counts only, so these do not affect them:",
        *(f"{b['image']} ({b['size']}): {b['heads_outside']} of {b['heads']} heads outside, furthest "
          f"{b['furthest_outside_px']} px" for b in bad),
        "Checked by eye (`results/qa/jhu_density_examples.png`, git-ignored): the density sits on the heads in the sparse, median, dense and largest samples, and a no-heads image (snowmen) has an empty map. val/4282 is visibly wrong: half its heads are piled in the bottom-right corner, which suggests it was labelled at a larger scale. train/0057 has a sharp-edged rectangle of higher density in its far crowd, which looks like uneven annotation.",
    ])
    figure = example_figure(processed, bad)
    print(f"{total_outside} heads outside their image; {len(bad)} images with a bad annotation; figure -> {figure}")


if __name__ == "__main__":
    main()
