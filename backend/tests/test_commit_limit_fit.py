"""Fine-tuning that fits the commit limit: the 1024 px dataset, the fixed validation subset, the once-only final
evaluation and the memory gate (CPU only)."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from app import csrnet_model, stride
from ml import memory_report, train_csrnet
from ml.dataset_index import choose_subset, read_index
from ml.memory_report import MemoryLog
from ml.prepare_dataset import main as prepare_main
from ml.train_csrnet import main as train_main
from tests.test_public_finetune import make_jhu
from tests.test_training import processed  # noqa: F401  (fixture: a tiny processed dataset)

TINY = ["--batch-size", "2", "--crop", "64", "--workers", "0", "--device", "cpu", "--no-pretrained", "--max-steps", "1"]


# the 1024 px dataset -------------------------------------------------------------------------------

def test_preparing_a_dataset_does_not_load_pytorch():
    code = "import ml.prepare_dataset, sys; print('torch' in sys.modules, 'numpy' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True)
    assert result.stdout.split() == ["False", "True"]


def test_stride_helpers_are_the_same_ones_the_model_uses():
    assert csrnet_model.stride_aligned_size is stride.stride_aligned_size and csrnet_model.OUTPUT_STRIDE == 8


def test_jhu_1024_limits_training_and_evaluation_images_and_keeps_counts(tmp_path, rng):
    raw = tmp_path / "jhu"
    make_jhu(raw, rng, {"train": [(2000, 1336)], "val": [(1600, 800), (96, 64)], "test": [(1200, 1600)]})
    prepare_main(["jhu_1024", "--root", str(raw), "--out", str(tmp_path / "p"), "--workers", "1"])
    samples = read_index(tmp_path / "p")
    assert sorted(s.split for s in samples) == ["test", "train", "val", "val"]
    for s in samples:
        assert max(s.width, s.height) <= 1024 and s.width % 8 == 0 and s.height % 8 == 0
        density = np.load(s.density)
        assert density.shape == (s.height // 8, s.width // 8) and density.sum() == pytest.approx(s.count, abs=1e-2)
    assert {s.id: s.width for s in samples}["val_v002"] == 96  # small images are not enlarged


# the fixed validation subset -----------------------------------------------------------------------

def test_the_validation_subset_is_fixed_whatever_the_order():
    ids = [f"val_{i:04d}" for i in range(500)]
    chosen = choose_subset(ids, 200)
    assert len(chosen) == 200 and chosen == choose_subset(reversed(ids), 200)
    assert chosen != choose_subset(ids, 200, seed=7)
    assert choose_subset(ids[:3], 200) == set(ids[:3])  # asking for more than there are takes them all


def test_every_epoch_scores_the_same_subset_and_a_run_cannot_change_it(processed, tmp_path, monkeypatch, capsys):  # noqa: F811
    seen = []

    def fake(model, loader, device, amp, on_image=None):
        seen.append([s.id for s in loader.dataset.samples])
        return {"mae": 1.0, "rmse": 1.0, "loss": 1.0}

    monkeypatch.setattr(train_csrnet, "evaluate_counts", fake)
    out = tmp_path / "w"
    common = ["--data", str(processed), "--out", str(out), "--name", "s", *TINY]
    train_main(common + ["--epochs", "2", "--val-subset", "1"])
    train_main(common + ["--epochs", "3", "--val-subset", "1", "--resume"])
    assert len(seen) == 3 and len(seen[0]) == 1 and seen[0] == seen[1] == seen[2]
    assert (out / "s_val_subset.txt").read_text().split() == seen[0]
    with pytest.raises(SystemExit) as stopped:
        train_main(common + ["--epochs", "4", "--resume"])
    assert stopped.value.code == train_csrnet.EXIT_DO_NOT_RETRY and "val_subset" in capsys.readouterr().out


# the final evaluation ------------------------------------------------------------------------------

def final_eval_run(data, tmp_path):
    init = tmp_path / "published.pth"
    torch.manual_seed(0)
    torch.save({"model": train_csrnet.CSRNet(pretrained_frontend=False).state_dict()}, init)
    final = tmp_path / "final.csv"
    common = ["--data", str(data), "--out", str(tmp_path / "w"), "--name", "f", "--init", str(init), "--baseline-val",
              "--val-subset", "1", "--final-eval", str(final), *TINY]
    train_main(common + ["--epochs", "1"])
    return final, common


def test_final_evaluation_runs_each_model_on_all_of_val_and_test_once(processed, tmp_path, capsys):  # noqa: F811
    final, common = final_eval_run(processed, tmp_path)
    with open(final, newline="") as f:
        rows = list(csv.DictReader(f))
    sizes = {"val": len(read_index(processed, ["val"])), "test": len(read_index(processed, ["test"]))}
    assert [(r["model"], r["split"]) for r in rows] == [("best", "val"), ("best", "test"), ("published", "val"), ("published", "test")]
    assert all(int(r["images"]) == sizes[r["split"]] for r in rows)
    capsys.readouterr()
    written = final.stat().st_mtime_ns
    train_main(common + ["--epochs", "1", "--resume"])  # finished already: it must not run again
    assert "final evaluation" not in capsys.readouterr().out and final.stat().st_mtime_ns == written


def test_a_crash_before_the_final_evaluation_is_made_up_on_resume(processed, tmp_path):  # noqa: F811
    final, common = final_eval_run(processed, tmp_path)
    final.unlink()
    train_main(common + ["--epochs", "1", "--resume"])
    assert final.exists()


def test_training_alone_never_reads_the_test_split(processed, tmp_path, monkeypatch):  # noqa: F811
    asked = []

    def spy(root, splits=None):
        asked.append(tuple(splits or ()))
        return read_index(root, splits)

    monkeypatch.setattr(train_csrnet, "read_index", spy)
    train_main(["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "t", "--epochs", "1", *TINY])
    assert asked and ("test",) not in asked and () not in asked


# the memory gate -----------------------------------------------------------------------------------

def gate_log(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=memory_report.FIELDS, restval="")
        writer.writeheader()
        for phase, free, low, limit in rows:
            writer.writerow({"phase": phase, "commit_free_mb": free, "commit_free_low_mb": low, "commit_limit_mb": limit,
                             "ram_free_low_mb": 900, "process_private_peak_mb": 1800, "torch_peak_reserved_mb": 800})
    return path


GOOD_RUN = [("start", 5000, 5000, 12000), ("validation baseline end", 4000, 3800, 12000),
            ("training epoch 1 end", 3300, 3100, 12000), ("validation epoch 1 end", 4000, 3900, 12000)]


def test_gate_passes_when_peak_commit_stays_far_enough_below_the_limit(tmp_path, capsys):
    out = tmp_path / "gate.json"
    log = gate_log(tmp_path / "m.csv", GOOD_RUN)
    assert memory_report.main(["gate", str(log), "--margin-mb", "1500", "--out", str(out), "--label", "x"]) == 0
    assert "PASS" in capsys.readouterr().out
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["passed"] and result["lowest_commit_free_mb"] == 3100 and result["run_uses_mb"] == 1900
    assert result["peak_commit_mb"] == 8900 and result["label"] == "x"
    assert {p["phase"] for p in result["phases"]} == {"startup", "validation baseline", "training", "validation"}


@pytest.mark.parametrize("rows, why", [
    ([*GOOD_RUN[:2], ("training epoch 1 end", 3000, 1499, 12000), GOOD_RUN[3]], "within 1499 MB"),  # a dip between rows counts
    (GOOD_RUN[:3], "no training epoch and validation finished"),
    ([*GOOD_RUN, ("crash during training epoch 2", 4000, 4000, 12000)], "crashed"),
    ([], "empty"),
])
def test_gate_fails_on_a_near_miss_an_unfinished_run_a_crash_or_no_data(tmp_path, capsys, rows, why):
    assert memory_report.main(["gate", str(gate_log(tmp_path / "m.csv", rows)), "--margin-mb", "1500"]) == 1
    output = capsys.readouterr().out
    assert "FAIL" in output and why in output


def test_gate_counts_the_process_peak_when_the_free_figure_understates_the_run(tmp_path):
    rows = [("start", 5000, 5000, 12000), ("training epoch 1 end", 4800, 4700, 12000), ("validation epoch 1 end", 4800, 4700, 12000)]
    out = tmp_path / "gate.json"
    memory_report.main(["gate", str(gate_log(tmp_path / "m.csv", rows)), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["run_uses_mb"] == 1800  # the process peak, not 5000 - 4700


def test_a_missing_log_fails_the_gate(tmp_path):
    assert memory_report.main(["gate", str(tmp_path / "none.csv")]) == 1


def test_memory_log_records_the_low_points_between_rows(tmp_path, monkeypatch):
    log = MemoryLog(tmp_path / "m.csv", sample_every_s=60)  # the test takes the samples itself
    values = iter([900, 300, 700])
    real = memory_report.system_memory
    monkeypatch.setattr(memory_report, "system_memory", lambda: {**real(), "commit_free_mb": next(values, 700)})
    log._low = {}
    log._sample()
    log._sample()
    log.row("training", 50)
    log.close()
    with open(tmp_path / "m.csv", newline="") as f:
        row = list(csv.DictReader(f))[-1]
    assert int(row["commit_free_low_mb"]) == 300  # the dip, though neither end of the interval saw it
