"""Phase 7: JHU-CROWD++ loader, and the fine-tuning settings (CPU only, tiny synthetic data)."""

import csv

import numpy as np
import pytest
import torch

from app.config import DATA_DIR
from app.csrnet_model import CSRNet, describe_weights
from app.image_io import write_image
from ml.annotations import load_jhu_gt, load_jhu_labels
from ml.dataset_index import Sample, read_index
from ml.prepare_dataset import main as prepare_main
from ml import train_csrnet
from ml.train_csrnet import main as train_main, reject_evaluation_frames
from tests.test_training import processed  # noqa: F401  (fixture: a tiny processed dataset)

TINY = ["--batch-size", "2", "--crop", "64", "--workers", "0", "--device", "cpu", "--no-pretrained", "--max-steps", "1"]


def make_jhu(root, rng, sizes=None):
    """Official layout: <split>/images/*.jpg, <split>/gt/*.txt ("x y w h o b"), <split>/image_labels.txt."""
    sizes = sizes or {"train": [(203, 157), (96, 64)], "val": [(120, 96)], "test": [(150, 100), (64, 64)]}
    for split, dims in sizes.items():
        lines = []
        for i, (w, h) in enumerate(dims, 1):
            name = f"{split[0]}{i:03d}"
            write_image(root / split / "images" / f"{name}.jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
            heads = 0 if (split, i) == ("test", 2) else 6 * i
            points = rng.uniform([0, 0], [w, h], (heads, 2))
            (root / split / "gt").mkdir(parents=True, exist_ok=True)
            (root / split / "gt" / f"{name}.txt").write_text(
                "".join(f"{x:.0f} {y:.0f} 20 22 1 0\n" for x, y in points), encoding="utf-8")
            lines.append(f"{name},{heads},street,0,0\n")
        (root / split / "image_labels.txt").write_text("".join(lines), encoding="utf-8")
    (root / "val" / "images" / "val.txt").write_text("v001.jpg\n", encoding="utf-8")  # as in the real download


def test_load_jhu_annotations(tmp_path):
    gt = tmp_path / "0001.txt"
    gt.write_text("106 114 24 25 1 0\n705 79 19 21 3 1\n", encoding="utf-8")
    np.testing.assert_array_equal(load_jhu_gt(gt), [[106, 114], [705, 79]])
    gt.write_text("", encoding="utf-8")  # nobody in the image
    assert load_jhu_gt(gt).shape == (0, 2)
    labels = tmp_path / "image_labels.txt"
    labels.write_text("0001,161,water park,0,0\n0002,0,street,3,1\n", encoding="utf-8")
    assert load_jhu_labels(labels) == {
        "0001": {"count": 161, "scene": "water park", "weather": 0, "distractor": False},
        "0002": {"count": 0, "scene": "street", "weather": 3, "distractor": True}}


def test_prepare_jhu_keeps_official_splits_and_counts(tmp_path, rng):
    raw = tmp_path / "jhu"
    make_jhu(raw, rng)
    out = tmp_path / "processed"
    prepare_main(["jhu", "--root", str(raw), "--out", str(out), "--workers", "1", "--val-fraction", "0.5"])
    samples = read_index(out)
    # The official val stays as it is, whatever --val-fraction says; the stray val.txt is not an image.
    assert {s.id: s.split for s in samples} == {"train_t001": "train", "train_t002": "train", "val_v001": "val",
                                                "test_t001": "test", "test_t002": "test"}
    for s in samples:
        density = np.load(s.density)
        assert s.width % 8 == 0 and s.height % 8 == 0 and density.shape == (s.height // 8, s.width // 8)
        assert density.sum() == pytest.approx(s.count, abs=1e-2)
    empty = next(s for s in samples if s.id == "test_t002")
    assert empty.count == 0 and np.load(empty.density).sum() == 0  # an image with nobody: an all-zero map


def test_prepare_jhu_limits_large_images_and_keeps_heads_outside_in_the_count(tmp_path, rng):
    raw = tmp_path / "jhu"
    make_jhu(raw, rng, {"train": [(400, 200)], "val": [(64, 64)], "test": [(64, 64)]})
    gt = raw / "train" / "gt" / "t001.txt"
    gt.write_text("10 10 5 5 1 0\n390 190 5 5 1 0\n500 300 5 5 1 0\n", encoding="utf-8")  # the last is off-image
    out = tmp_path / "processed"
    prepare_main(["jhu", "--root", str(raw), "--out", str(out), "--workers", "1", "--max-side", "200"])
    sample = read_index(out, ["train"])[0]
    assert (sample.width, sample.height) == (200, 96)
    assert sample.count == 3 and np.load(sample.density).sum() == pytest.approx(3, abs=1e-3)


def test_prepare_jhu_refuses_images_without_annotations(tmp_path, rng):
    raw = tmp_path / "jhu"
    make_jhu(raw, rng)
    (raw / "train" / "gt" / "t002.txt").unlink()
    with pytest.raises(FileNotFoundError, match="match one to one"):
        prepare_main(["jhu", "--root", str(raw), "--out", str(tmp_path / "out"), "--workers", "1"])


@pytest.mark.parametrize("image, sample_id", [
    (DATA_DIR / "eval" / "frames" / "kumbh_eval" / "frame_01.png", "frame_01"),  # used from where it lies
    ("elsewhere/images/kumbh_eval_frame_01.jpg", "x"),                           # copied, name kept
    ("elsewhere/images/x.jpg", "kumbh_eval_frame_01"),                           # prepared into a dataset
])
def test_training_refuses_evaluation_frames(image, sample_id):
    bad = Sample(sample_id, "train", image, "d.npy", 1.0, "", 64, 64)
    good = Sample("train_0001", "train", "processed/jhu/images/train_0001.jpg", "d.npy", 1.0, "", 64, 64)
    reject_evaluation_frames([good])
    with pytest.raises(SystemExit, match="evaluation frames"):
        reject_evaluation_frames([good, bad])


def log_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def scripted_val(monkeypatch, maes):
    """Validation returns these MAEs in turn, then keeps the last one: the runs below test decisions, not learning."""
    remaining = list(maes)

    def fake(model, loader, device, amp, on_image=None):
        mae = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return {"mae": mae, "rmse": mae, "loss": mae, "preds": [], "gts": []}

    monkeypatch.setattr(train_csrnet, "evaluate_counts", fake)


def save_init(path):
    torch.manual_seed(0)
    model = CSRNet(pretrained_frontend=False)
    torch.save({"model": model.state_dict()}, path)
    return model


def test_baseline_is_scored_first_and_is_the_mae_to_beat(processed, tmp_path):  # noqa: F811
    init = tmp_path / "published.pth"
    save_init(init)
    out = tmp_path / "w"
    common = ["--data", str(processed), "--out", str(out), "--name", "ft", "--init", str(init), "--baseline-val",
              "--lr", "1e-12", *TINY]  # a rate this small cannot change the model noticeably
    train_main(common + ["--epochs", "1"])
    rows = log_rows(out / "ft_log.csv")
    assert [r["epoch"] for r in rows] == ["0", "1"] and rows[0]["train_loss"] == "nan"
    best = torch.load(out / "ft_best.pth", map_location="cpu", weights_only=True)
    assert best["val_mae"] == pytest.approx(min(float(r["val_mae"]) for r in rows), abs=1e-3)
    assert best["provenance"]["init"] == "published.pth"
    assert describe_weights(best, out / "ft_best.pth")["kind"] == "trained"
    last = torch.load(out / "ft_last.pth", map_location="cpu", weights_only=True)
    assert last["best_mae"] == pytest.approx(best["val_mae"], abs=1e-3)

    train_main(common + ["--epochs", "2", "--resume"])  # the baseline is not scored again
    assert [r["epoch"] for r in log_rows(out / "ft_log.csv")] == ["0", "1", "2"]


def test_published_weights_stay_best_when_no_epoch_beats_them(processed, tmp_path, monkeypatch):  # noqa: F811
    init = tmp_path / "published.pth"
    model = save_init(init)
    out = tmp_path / "w"
    scripted_val(monkeypatch, [10.0, 11.0])
    train_main(["--data", str(processed), "--out", str(out), "--name", "ft", "--init", str(init), "--baseline-val",
                "--lr", "1e-3", "--epochs", "1", *TINY])
    best = torch.load(out / "ft_best.pth", map_location="cpu", weights_only=True)
    last = torch.load(out / "ft_last.pth", map_location="cpu", weights_only=True)
    assert best["epoch"] == 0 and best["val_mae"] == 10.0
    assert all(torch.equal(best["model"][key], value) for key, value in model.state_dict().items())
    assert any(not torch.equal(last["model"][key], value) for key, value in model.state_dict().items())  # it did train


def test_an_epoch_that_beats_the_published_weights_becomes_best(processed, tmp_path, monkeypatch):  # noqa: F811
    init = tmp_path / "published.pth"
    save_init(init)
    out = tmp_path / "w"
    scripted_val(monkeypatch, [10.0, 9.0])
    train_main(["--data", str(processed), "--out", str(out), "--name", "ft", "--init", str(init), "--baseline-val",
                "--epochs", "1", *TINY])
    best = torch.load(out / "ft_best.pth", map_location="cpu", weights_only=True)
    assert best["epoch"] == 1 and best["val_mae"] == 9.0


def test_early_stop_counts_from_the_baseline(processed, tmp_path, monkeypatch):  # noqa: F811
    init = tmp_path / "published.pth"
    save_init(init)
    out = tmp_path / "w"
    scripted_val(monkeypatch, [10.0, 11.0])
    train_main(["--data", str(processed), "--out", str(out), "--name", "ft", "--init", str(init), "--baseline-val",
                "--epochs", "50", "--early-stop", "2", *TINY])
    assert [r["epoch"] for r in log_rows(out / "ft_log.csv")] == ["0", "1", "2"]
    assert "early stop at epoch 2" in torch.load(out / "ft_last.pth", map_location="cpu", weights_only=True)["finished"]


def test_baseline_needs_init(processed, tmp_path):  # noqa: F811
    with pytest.raises(SystemExit, match="needs --init"):
        train_main(["--data", str(processed), "--out", str(tmp_path), "--baseline-val", "--epochs", "1", *TINY])


def test_learning_rate_stops_at_its_floor(processed, tmp_path, monkeypatch):  # noqa: F811
    out = tmp_path / "w"
    scripted_val(monkeypatch, [10.0])  # never improves: halves after every epoch once patience is 0
    train_main(["--data", str(processed), "--out", str(out), "--name", "floor", "--lr", "2e-6", "--min-lr", "5e-7",
                "--patience", "0", "--epochs", "6", *TINY])
    rates = [float(r["lr"]) for r in log_rows(out / "floor_log.csv")]
    assert rates == pytest.approx([2e-6, 1e-6, 5e-7, 5e-7, 5e-7, 5e-7])


def test_without_a_floor_the_rate_keeps_halving_as_before(processed, tmp_path, monkeypatch):  # noqa: F811
    out = tmp_path / "w"
    scripted_val(monkeypatch, [10.0])
    train_main(["--data", str(processed), "--out", str(out), "--name", "old", "--lr", "2e-6", "--patience", "0",
                "--epochs", "4", *TINY])
    assert [float(r["lr"]) for r in log_rows(out / "old_log.csv")] == pytest.approx([2e-6, 1e-6, 5e-7, 2.5e-7])


def test_validation_can_run_without_a_worker_process(processed, tmp_path):  # noqa: F811
    out = tmp_path / "w"
    train_main(["--data", str(processed), "--out", str(out), "--name", "v", "--epochs", "1", "--val-workers", "0", *TINY])
    assert (out / "v_best.pth").exists()
