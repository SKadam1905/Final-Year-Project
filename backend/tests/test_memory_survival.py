"""Surviving memory shortage in training: the validation cap, tiles, retries and the crash limit (CPU only)."""

import csv
import inspect
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from app.config import REPO_ROOT
from app.image_io import write_image
from ml import datasets, memory_report, train_csrnet
from ml.dataset_index import Sample
from ml.datasets import CrowdDataset, capped_size, fit_longest_side
from ml.evaluate import main as evaluate_main
from ml.memory_report import MemoryLog, crash_signature, is_out_of_memory, report_crash, retry_on_memory, snapshot
from ml.tiled_forward import forward_density, tiled_density
from ml.train_csrnet import evaluate_counts, train_one_epoch
from ml.train_csrnet import main as train_main
from tests.test_training import processed  # noqa: F401  (fixture: a tiny processed dataset)

TINY = ["--batch-size", "2", "--crop", "64", "--workers", "0", "--device", "cpu", "--no-pretrained", "--max-steps", "1"]
CPU = torch.device("cpu")
# Every way the commit shortage appeared in the crash log of the failed run, and Windows' own wording.
MEMORY_ERRORS = [
    MemoryError("Unable to allocate 30.6 MiB for an array with shape (1336, 2000, 3) and data type float32"),
    RuntimeError("[enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory: you tried to allocate 2359296 bytes."),
    torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 144.00 MiB. GPU 0 has a total capacity of 4.00 GiB of which 2.84 GiB is free."),
    RuntimeError("bad allocation"),
    RuntimeError("GET was unable to find an engine to execute this computation"),
    RuntimeError("CUDA error: unknown error"),
    RuntimeError("OpenCV(5.0.0) alloc.cpp:73: error: (-4:Insufficient memory) Failed to allocate 8016000 bytes"),
    OSError("[WinError 1455] The paging file is too small for this operation to complete"),
]


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(memory_report.time, "sleep", lambda s: None)


# recognising memory errors -------------------------------------------------------------------------

@pytest.mark.parametrize("error", MEMORY_ERRORS, ids=lambda e: str(e)[:30])
def test_every_form_of_the_shortage_is_one_cause(error):
    assert is_out_of_memory(error) and crash_signature(error) == "out of memory"


def test_other_errors_keep_their_identity_with_numbers_ignored():
    bad = ValueError("train_0001: image 64x48 and density (6, 8) disagree")
    assert not is_out_of_memory(bad) and not is_out_of_memory(FileNotFoundError("no such file"))
    assert crash_signature(bad) == crash_signature(ValueError("train_0002: image 96x48 and density (6, 12) disagree"))
    assert crash_signature(bad).startswith("ValueError: ")
    assert crash_signature(bad) != crash_signature(KeyError("train_0001"))


def test_retry_releases_memory_then_succeeds_or_gives_up(monkeypatch):
    released = []
    monkeypatch.setattr(memory_report, "release_memory", lambda: released.append(1))
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise MemoryError("Unable to allocate")
        return "ok"

    assert retry_on_memory(flaky) == "ok" and len(calls) == 3 and len(released) == 2
    with pytest.raises(MemoryError):
        retry_on_memory(lambda: (_ for _ in ()).throw(MemoryError("still")), attempts=2)
    calls.clear()

    def wrong():
        calls.append(1)
        raise ValueError("not memory")

    with pytest.raises(ValueError):
        retry_on_memory(wrong)
    assert len(calls) == 1  # another kind of error is not retried


# measuring -----------------------------------------------------------------------------------------

def test_snapshot_measures_the_system_and_this_process():
    values = snapshot()
    assert values["commit_limit_mb"] > 0 and values["commit_free_mb"] >= 0 and values["process_private_mb"] > 0
    assert values["commit_free_mb"] <= values["commit_limit_mb"]
    assert "commit free" in memory_report.describe(values)
    assert "VRAM free ?" in memory_report.describe({})  # what could not be measured shows as unknown


def test_memory_log_and_crash_report_write_their_files(tmp_path, capsys):
    MemoryLog(None).row("nothing happens")
    log = MemoryLog(tmp_path / "sub" / "memory.csv")
    log.row("training", 50)
    log.start_phase("validation")
    with open(tmp_path / "sub" / "memory.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["phase"], r["step"]) for r in rows] == [("training", "50"), ("validation", "0")]
    assert int(rows[0]["commit_free_mb"]) >= 0

    report_crash(tmp_path / "x" / "crash.txt", "validation epoch 3", MemoryError("Unable to allocate 30 MiB"))
    cause, detail = (tmp_path / "x" / "crash.txt").read_text(encoding="utf-8").splitlines()
    assert cause == "out of memory" and detail.startswith("during validation epoch 3 | RAM free")
    assert "[crash] during validation epoch 3: out of memory" in capsys.readouterr().out


# the validation cap --------------------------------------------------------------------------------

@pytest.mark.parametrize("size, cap, expected", [((2048, 1536), 1536, (1536, 1152)), ((1336, 2000), 1024, (688, 1024)),
                                                 ((640, 360), 1536, (640, 360)), ((2048, 1536), 0, (2048, 1536))])
def test_capped_size(size, cap, expected):
    w, h = capped_size(*size, cap)
    assert (w, h) == expected and w % 8 == 0


def test_cap_keeps_the_count_and_the_map_matches_the_image(rng):
    image = rng.integers(0, 255, (1536, 2048, 3), dtype=np.uint8)
    density = rng.uniform(0, 0.01, (192, 256)).astype(np.float32)
    small_image, small_density = fit_longest_side(image, density, 1024)
    assert small_image.shape[:2] == (768, 1024) and small_density.shape == (96, 128)
    assert small_density.sum() == pytest.approx(density.sum(), rel=1e-5)

    empty_image, empty_density = fit_longest_side(image, np.zeros_like(density), 1024)
    assert empty_density.shape == (96, 128) and empty_density.sum() == 0  # nobody in the image

    same_image, same_density = fit_longest_side(image, density, 4096)
    assert same_image is image and same_density is density


def make_sample(tmp_path, rng, w=256, h=128, heads=7.0):
    image, density = tmp_path / "s.jpg", tmp_path / "s.npy"
    write_image(image, rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    grid = rng.uniform(0, 1, (h // 8, w // 8)).astype(np.float32)
    np.save(density, grid * heads / grid.sum())
    return Sample("s", "val", image, density, heads, "", w, h)


def test_dataset_caps_evaluation_images_only(tmp_path, rng):
    sample = make_sample(tmp_path, rng)
    image, density, count = CrowdDataset([sample], train=False, max_side=128)[0]
    assert image.shape == (3, 64, 128) and density.shape == (1, 8, 16)
    assert float(density.sum()) == pytest.approx(7.0, rel=1e-4) and float(count) == 7.0
    crop, crop_density, _ = CrowdDataset([sample], train=True, crop_size=64, max_side=128)[0]
    assert crop.shape == (3, 64, 64) and crop_density.shape == (1, 8, 8)  # training ignores the cap


def test_dataset_survives_a_failed_allocation(tmp_path, rng, monkeypatch):
    sample = make_sample(tmp_path, rng)
    real, calls = datasets.read_image, []

    def flaky(path):
        calls.append(path)
        if len(calls) == 1:
            raise MemoryError("Unable to allocate 30.6 MiB")
        return real(path)

    monkeypatch.setattr(datasets, "read_image", flaky)
    assert CrowdDataset([sample], train=False)[0][0].shape == (3, 128, 256) and len(calls) == 2


# tiles ---------------------------------------------------------------------------------------------

class CellMean(nn.Module):
    """Like CSRNet in shape only: (N, 1, H/8, W/8), each cell depending on its own 8 x 8 pixels."""

    def __init__(self, fails_above: int = 10**9, error: Exception | None = None) -> None:
        super().__init__()
        self.fails_above, self.error, self.sizes = fails_above, error, []

    def forward(self, x):
        self.sizes.append(x.shape[2] * x.shape[3])
        if x.shape[2] * x.shape[3] > self.fails_above:
            raise self.error
        return F.avg_pool2d(x.mean(dim=1, keepdim=True), 8)


def test_tiles_rebuild_the_whole_map(rng):
    image = torch.from_numpy(rng.uniform(0, 1, (1, 3, 1024, 1536)).astype(np.float32))
    whole = CellMean()(image)
    model = CellMean()
    tiled = tiled_density(model, image, CPU, False)
    assert tiled.shape == whole.shape and torch.allclose(tiled, whole, atol=1e-5)
    assert max(model.sizes) == 512 * 512 and len(model.sizes) > 1


def test_images_smaller_than_a_tile_work_too():
    image = torch.ones(1, 3, 64, 96)
    assert tiled_density(CellMean(), image, CPU, False).shape == (1, 1, 8, 12)


@pytest.mark.parametrize("error", MEMORY_ERRORS[1:6], ids=lambda e: str(e)[:30])
def test_an_image_that_does_not_fit_falls_back_to_tiles(error):
    image = torch.ones(1, 3, 1024, 1024)
    out, used_tiles = forward_density(CellMean(fails_above=600 * 600, error=error), image, CPU, False)
    assert used_tiles and out.shape == (1, 1, 128, 128) and float(out.sum()) == pytest.approx(128 * 128)


def test_an_image_that_fits_uses_no_tiles_and_other_errors_are_not_hidden():
    image = torch.ones(1, 3, 1024, 1024)
    model = CellMean()
    assert forward_density(model, image, CPU, False)[1] is False and len(model.sizes) == 1
    with pytest.raises(ValueError):
        forward_density(CellMean(fails_above=1, error=ValueError("a bug")), image, CPU, False)


def test_validation_counts_every_image_and_reports_tiles():
    big, small = torch.ones(1, 3, 1024, 1024), torch.ones(1, 3, 256, 256)
    loader = [(big, torch.zeros(1, 1, 128, 128), torch.tensor([100.0])),
              (small, torch.zeros(1, 1, 32, 32), torch.tensor([1000.0]))]
    seen = []
    model = CellMean(fails_above=600 * 600, error=torch.OutOfMemoryError("CUDA out of memory."))
    result = evaluate_counts(model, loader, CPU, False, on_image=seen.append)
    assert result["tiled"] == 1 and seen == [1, 2]
    assert result["preds"] == pytest.approx([128 * 128, 32 * 32]) and result["gts"] == [100.0, 1000.0]


# training steps ------------------------------------------------------------------------------------

def tiny_training(fails: int):
    class Flaky(nn.Conv2d):
        failures = fails

        def forward(self, x):
            if Flaky.failures:
                Flaky.failures -= 1
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 144.00 MiB.")
            return super().forward(x)

    model = Flaky(3, 1, 8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loader = [(torch.ones(2, 3, 64, 64), torch.ones(2, 1, 8, 8), torch.zeros(2))]
    return model, loader, optimizer, scaler


def test_a_training_step_that_runs_out_is_repeated():
    model, loader, optimizer, scaler = tiny_training(fails=1)
    before = model.weight.detach().clone()
    assert train_one_epoch(model, loader, optimizer, scaler, CPU, False) > 0
    assert not torch.equal(before, model.weight)  # the repeated step did train


def test_a_training_step_that_keeps_running_out_becomes_a_crash():
    model, loader, optimizer, scaler = tiny_training(fails=5)
    with pytest.raises(torch.OutOfMemoryError):
        train_one_epoch(model, loader, optimizer, scaler, CPU, False)


# the whole trainer ---------------------------------------------------------------------------------

def test_memory_log_covers_each_phase(processed, tmp_path):  # noqa: F811
    log = tmp_path / "memory.csv"
    train_main(["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "m", "--epochs", "1",
                "--memory-log", str(log), *TINY])
    with open(log, newline="") as f:
        phases = [r["phase"] for r in csv.DictReader(f)]
    assert phases[:2] == ["start", "ready"]
    for phase in ("training epoch 1", "training epoch 1 end", "validation epoch 1", "validation epoch 1 end"):
        assert phase in phases


def test_a_crash_records_its_cause_and_the_memory(processed, tmp_path, monkeypatch):  # noqa: F811
    def out_of_memory(*args, **kwargs):
        raise MemoryError("Unable to allocate 30.6 MiB for an array")

    monkeypatch.setattr(train_csrnet, "evaluate_counts", out_of_memory)
    crash = tmp_path / "crash.txt"
    with pytest.raises(MemoryError):
        train_main(["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "c", "--epochs", "1",
                    "--crash-file", str(crash), *TINY])
    cause, detail = crash.read_text(encoding="utf-8").splitlines()
    assert cause == "out of memory" and detail.startswith("during validation epoch 1 | RAM free")
    assert "commit free" in detail and "process" in detail


def test_validation_runs_largest_first_with_the_cap(processed, tmp_path, monkeypatch):  # noqa: F811
    seen = {}

    def fake(model, loader, device, amp, on_image=None):
        seen["sizes"] = [s.width * s.height for s in loader.dataset.samples]
        seen["max_side"], seen["workers"] = loader.dataset.max_side, loader.num_workers
        return {"mae": 1.0, "rmse": 1.0, "loss": 1.0}

    monkeypatch.setattr(train_csrnet, "evaluate_counts", fake)
    train_main(["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "o", "--epochs", "1",
                "--val-max-side", "64", "--val-workers", "0", *TINY])
    assert seen["max_side"] == 64 and seen["workers"] == 0 and seen["sizes"] == sorted(seen["sizes"], reverse=True)


def test_a_run_cannot_resume_with_another_cap(processed, tmp_path, capsys):  # noqa: F811
    common = ["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "r", *TINY]
    train_main(common + ["--epochs", "1", "--val-max-side", "64"])
    with pytest.raises(SystemExit) as stopped:
        train_main(common + ["--epochs", "2", "--resume"])
    assert stopped.value.code == train_csrnet.EXIT_DO_NOT_RETRY
    assert "not comparable" in capsys.readouterr().out
    train_main(common + ["--epochs", "2", "--resume", "--val-max-side", "64"])  # the same cap resumes
    with open(tmp_path / "w" / "r_log.csv", newline="") as f:
        assert [r["epoch"] for r in csv.DictReader(f)] == ["1", "2"]


@pytest.mark.parametrize("flags, persistent", [(["--release-workers"], False), ([], True)])
def test_release_workers_shuts_the_training_worker_down_between_epochs(processed, tmp_path, monkeypatch, flags, persistent):  # noqa: F811
    seen = []

    def spy(dataset, **kwargs):
        seen.append(kwargs["persistent_workers"])
        return DataLoader(dataset, **{**kwargs, "num_workers": 0, "persistent_workers": False})  # no real process in a test

    monkeypatch.setattr(train_csrnet, "DataLoader", spy)
    args = ["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "p", "--epochs", "1", *TINY]
    args[args.index("--workers") + 1] = "1"
    train_main(args + ["--val-workers", "0", *flags])
    assert seen == [persistent, False]  # validation never has a worker here


def test_blas_threads_are_limited_before_numpy_loads():
    source = inspect.getsource(train_csrnet)
    assert source.index('setdefault("OPENBLAS_NUM_THREADS", "1")') < source.index("import numpy")


def test_evaluate_can_use_the_same_cap(processed, tmp_path, capsys):  # noqa: F811
    train_main(["--data", str(processed), "--out", str(tmp_path / "w"), "--name", "e", "--epochs", "1", *TINY])
    evaluate_main(["--weights", str(tmp_path / "w" / "e_best.pth"), "--data", str(processed), "--device", "cpu",
                   "--out", str(tmp_path / "r"), "--vis-every", "0", "--max-side", "64"])
    assert "longest side limited to 64 px" in capsys.readouterr().out


# the training loop (the real PowerShell script, with a fake trainer) -------------------------------

FAKE_TRAINER = r'''
"""Does what the next line of plan.txt says: ok, memory, other, native, settings; "+" first adds an epoch row."""
import sys
from pathlib import Path

plan = Path("plan.txt").read_text().split()
Path("plan.txt").write_text("\n".join(plan[1:]))
step = plan[0]
args = sys.argv[1:]
crash_file = Path(args[args.index("--crash-file") + 1])
log = Path(args[args.index("--log") + 1])
if step.startswith("+"):
    with open(log, "a") as f:
        f.write("1,1,1,1,1,1,1\n")
    step = step[1:]
if step == "ok":
    print("finished")
    sys.exit(0)
if step == "memory":
    crash_file.write_text("out of memory\nduring validation epoch 2 | RAM free 400 MB, commit free 90 of 13804 MB\n")
elif step == "other":
    crash_file.write_text("ValueError: image N disagrees\nduring training epoch 2 | RAM free 400 MB\n")
elif step == "settings":
    sys.exit(3)
sys.exit(7)
'''


@pytest.fixture
def fake_project(tmp_path):
    if not shutil.which("powershell"):
        pytest.skip("needs Windows PowerShell")
    backend = tmp_path / "backend"
    backend.mkdir()
    (tmp_path / "out").mkdir()
    (backend / "fake_trainer.py").write_text(FAKE_TRAINER, encoding="utf-8")
    (tmp_path / "py.bat").write_text(f'@"{sys.executable}" %*\n', encoding="utf-8")
    return tmp_path


def run_loop(root: Path, plan: str, *options: str) -> tuple[str, list[str], list[str]]:
    """Runs scripts/train_loop.ps1; returns its status line, its crash log, and the plan steps left unused."""
    (root / "backend" / "plan.txt").write_text(plan)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(REPO_ROOT / "scripts" / "train_loop.ps1"), "-Root", str(root), "-Python", r"..\py.bat",
                    "-Module", "fake_trainer", "-Name", "x", "-OutDir", "out", "-Data", "d", "-RetryDelayS", "0", *options],
                   check=True, timeout=120, capture_output=True)
    crash_log = root / "out" / "crashes.log"
    return ((root / "out" / "train_status.txt").read_text(encoding="utf-8", errors="replace").strip(),
            crash_log.read_text(encoding="utf-8", errors="replace").splitlines() if crash_log.exists() else [],
            (root / "backend" / "plan.txt").read_text().split())


def test_loop_stops_after_three_identical_crashes_and_logs_memory(fake_project):
    status, crashes, unused = run_loop(fake_project, "memory memory memory memory ok")
    assert status.startswith("failed: the same crash 3 times") and "out of memory" in status
    assert len(crashes) == 3 and unused == ["memory", "ok"]  # never ran the 4th
    assert "out of memory" in crashes[0] and "at the crash: during validation epoch 2 | RAM free 400 MB, commit free 90" in crashes[0]
    assert "after it: RAM free" in crashes[0] and "commit free" in crashes[0].split("after it:")[1]


def test_loop_counts_same_crashes_even_with_others_in_between(fake_project):
    status, crashes, unused = run_loop(fake_project, "memory other memory other memory ok")
    assert status.startswith("failed: the same crash 3 times") and len(crashes) == 5 and unused == ["ok"]


def test_loop_gives_up_after_too_many_different_crashes(fake_project):
    status, crashes, unused = run_loop(fake_project, "memory memory other other native native ok", "-MaxCrashes", "6")
    assert status.startswith("failed: 6 crashes") and len(crashes) == 6 and unused == ["ok"]


def test_a_finished_epoch_resets_the_count(fake_project):
    status, crashes, unused = run_loop(fake_project, "memory memory +memory +memory +memory ok")
    assert status.startswith("done:") and len(crashes) == 5 and not unused


def test_loop_finishes_normally_and_a_native_crash_is_recorded_by_its_exit_code(fake_project):
    status, crashes, unused = run_loop(fake_project, "native ok")
    assert status.startswith("done:") and len(crashes) == 1 and "exit code 7" in crashes[0]


def test_a_settings_problem_is_not_retried(fake_project):
    status, crashes, unused = run_loop(fake_project, "settings ok")
    assert status.startswith("failed: settings problem") and not crashes and unused == ["ok"]


def test_loop_will_not_start_without_enough_commit(fake_project):
    status, crashes, unused = run_loop(fake_project, "ok", "-MinFreeCommitMb", "99999999", "-MemoryWaitS", "0")
    assert status.startswith("failed: only") and "commit" in status and unused == ["ok"]  # the trainer never started
    assert "not started" in crashes[0]
