r"""Memory on Windows: what the system can still give, what a process holds, and how to survive running out.

An allocation on Windows fails when the system's *commit* is used up (commit limit = RAM + page files),
however much RAM or VRAM looks free. GPU memory counts too: VRAM that CUDA has reserved is charged to the
process's commit, about 1:1 (measured on the RTX 2050: 1,026 MB reserved added 988 MB of private bytes, and
empty_cache gave back 833 MB). So torch's cached VRAM can starve numpy of 30 MB, and CUDA can fail on 144 MiB
with 2.8 GiB of VRAM free. The same shortage shows up under many different error messages (see
MEMORY_MESSAGES); this module treats them as one cause.

    python -m ml.memory_report gate ..\results\public_finetune\memory_log.csv --margin-mb 1500

reads a training run's memory log and says whether its peak commit stayed that far below the limit (exit
code 0 if it did). MemoryLog samples twice a second, so a brief peak between log rows still counts.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")

# Every message the commit shortage produced in results/public_finetune/train_stdout.log, plus Windows' own.
MEMORY_MESSAGES = ("out of memory", "not enough memory", "bad allocation", "insufficient memory", "unable to allocate",
                   "unable to find an engine", "cuda error: unknown error", "paging file is too small")
OUT_OF_MEMORY = "out of memory"
FIELDS = ["time", "phase", "step", "ram_free_mb", "commit_free_mb", "commit_limit_mb", "process_private_mb",
          "workers_private_mb", "vram_free_mb", "torch_allocated_mb", "torch_reserved_mb", "torch_peak_reserved_mb",
          "ram_free_low_mb", "commit_free_low_mb", "process_private_peak_mb"]
LOW_FIELDS = {"ram_free_mb": "ram_free_low_mb", "commit_free_mb": "commit_free_low_mb"}
MB = 2**20


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("ram_total", ctypes.c_ulonglong),
                ("ram_free", ctypes.c_ulonglong), ("commit_limit", ctypes.c_ulonglong),
                ("commit_free", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                ("virtual_free", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]


def system_memory() -> dict:
    """Free RAM, and the free and total commit (MB). Off Windows, commit means RAM + swap."""
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return {"ram_free_mb": status.ram_free // MB, "commit_free_mb": status.commit_free // MB,
                "commit_limit_mb": status.commit_limit // MB}
    import psutil

    ram, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {"ram_free_mb": ram.available // MB, "commit_free_mb": (ram.available + swap.free) // MB,
            "commit_limit_mb": (ram.total + swap.total) // MB}


def process_memory() -> dict:
    """This process's private bytes (its share of the commit) and its loader workers' (MB)."""
    import psutil

    def private(process) -> int:
        info = process.memory_info()
        return getattr(info, "private", info.rss)

    me = psutil.Process()
    workers = 0
    for child in me.children(recursive=True):
        try:
            workers += private(child)
        except psutil.Error:  # a worker that has just exited
            pass
    return {"process_private_mb": private(me) // MB, "workers_private_mb": workers // MB}


def gpu_memory() -> dict:
    """VRAM free on the card and torch's share of it (MB); empty if this process has not used CUDA."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return {}
    free, _ = torch.cuda.mem_get_info()
    return {"vram_free_mb": free // MB, "torch_allocated_mb": torch.cuda.memory_allocated() // MB,
            "torch_reserved_mb": torch.cuda.memory_reserved() // MB,
            "torch_peak_reserved_mb": torch.cuda.max_memory_reserved() // MB}


def snapshot() -> dict:
    """Everything above. Used while handling a crash, so a part that fails is simply left out."""
    result = {}
    for part in (system_memory, process_memory, gpu_memory):
        try:
            result.update(part())
        except Exception:  # noqa: BLE001  (low memory can break the measuring as well)
            pass
    return result


def describe(values: dict) -> str:
    return ("RAM free {ram_free_mb} MB, commit free {commit_free_mb} of {commit_limit_mb} MB, process {process_private_mb} MB, "
            "workers {workers_private_mb} MB, VRAM free {vram_free_mb} MB, torch allocated {torch_allocated_mb} MB, "
            "reserved {torch_reserved_mb} MB").format_map(_Missing(values))


class _Missing(dict):
    def __missing__(self, key: str) -> str:
        return "?"


def is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or any(text in str(exc).lower() for text in MEMORY_MESSAGES)


def crash_signature(exc: BaseException) -> str:
    """What makes two crashes "the same": every memory error is one cause, whatever its wording and size;
    other errors match on their type and first line, with numbers ignored."""
    if is_out_of_memory(exc):
        return OUT_OF_MEMORY
    first_line = (str(exc).splitlines() or [""])[0]
    return f"{type(exc).__name__}: {re.sub(r'[0-9]+', 'N', first_line)}"[:200]


def report_crash(path: str | Path | None, phase: str, exc: BaseException) -> None:
    """Print a crash's cause and the memory at that moment; write them to `path` for the training loop."""
    signature, memory = crash_signature(exc), describe(snapshot())
    print(f"[crash] during {phase}: {signature} | {memory}", flush=True)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(f"{signature}\nduring {phase} | {memory}\n", encoding="utf-8")


def release_memory() -> None:
    """Give back what can be given back. Cached VRAM is commit, so this also makes room for numpy and OpenCV."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def retry_on_memory(action: Callable[[], T], attempts: int = 3, wait_s: float = 2.0) -> T:
    """Run `action`; when memory runs out, release what this process caches, wait and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts or not is_out_of_memory(exc):
                raise
        # Outside the except block: the exception's traceback would keep the failed step's tensors alive.
        release_memory()
        time.sleep(wait_s)
    raise AssertionError("unreachable")


class MemoryLog:
    """Rows of `snapshot()` in a CSV, so that a night's memory use can be read in the morning. A background thread
    samples between rows, so each row also has the lowest free RAM and commit and the highest private bytes since
    the row before. No path: does nothing."""

    def __init__(self, path: str | Path | None, sample_every_s: float = 0.5) -> None:
        self.path = Path(path) if path else None
        self._low: dict[str, int] = {}
        self._stop = threading.Event()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                with open(self.path, "w", newline="") as f:
                    csv.writer(f).writerow(FIELDS)
            self._sample()
            threading.Thread(target=self._sample_until_closed, args=(sample_every_s,), daemon=True,
                             name="memory-log").start()

    def _sample(self) -> dict:
        try:
            values = {**system_memory(), **process_memory()}
        except Exception:  # noqa: BLE001  (low memory can break the measuring as well)
            return {}
        for field, low in LOW_FIELDS.items():
            self._low[low] = min(self._low.get(low, values[field]), values[field])
        self._low["process_private_peak_mb"] = max(self._low.get("process_private_peak_mb", 0), values["process_private_mb"])
        return values

    def _sample_until_closed(self, every_s: float) -> None:
        while not self._stop.wait(every_s):
            self._sample()

    def close(self) -> None:
        self._stop.set()

    def row(self, phase: str, step: int = 0) -> None:
        if self.path is None:
            return
        self._sample()
        low, self._low = self._low, {}
        values = {"time": time.strftime("%H:%M:%S"), "phase": phase, "step": step, **snapshot(), **low}
        try:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS, restval="").writerow(values)
        except OSError:  # the log must never be what stops a run (the file open in Excel, say)
            pass

    def start_phase(self, phase: str) -> None:
        """Log `phase` with torch's peak counter reset, so the next rows show the peak of this phase alone."""
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        self.row(phase)


def phase_group(phase: str) -> str:
    """"validation epoch 3 end" -> "validation": the log's phases, as the gate's table shows them."""
    for group in ("validation baseline", "validation", "training", "final evaluation", "crash"):
        if phase.startswith(group):
            return group
    return "startup"


def read_memory_log(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _number(row: dict, *fields: str) -> int | None:
    for field in fields:
        if row.get(field):
            return int(row[field])
    return None


def gate_summary(rows: list[dict], margin_mb: int) -> dict:
    """Did commit stay `margin_mb` below the limit through the logged run, one full training epoch and validation
    included? The limit is taken at each row, because an automatic page file moves it during a run."""
    if not rows:
        return {"passed": False, "reason": "the memory log is empty", "margin_mb": margin_mb, "phases": []}
    groups: dict[str, dict] = {}
    lowest_free, peak_committed, peak_private = None, 0, 0
    for row in rows:
        peak_private = max(peak_private, _number(row, "process_private_peak_mb", "process_private_mb") or 0)
        free = _number(row, "commit_free_low_mb", "commit_free_mb")
        limit = _number(row, "commit_limit_mb")
        if free is None or limit is None:
            continue
        lowest_free = free if lowest_free is None else min(lowest_free, free)
        peak_committed = max(peak_committed, limit - free)
        group = groups.setdefault(phase_group(row["phase"]), {
            "phase": phase_group(row["phase"]), "lowest_commit_free_mb": free, "lowest_ram_free_mb": 10**9,
            "peak_process_private_mb": 0, "peak_vram_reserved_mb": 0})
        group["lowest_commit_free_mb"] = min(group["lowest_commit_free_mb"], free)
        group["lowest_ram_free_mb"] = min(group["lowest_ram_free_mb"], _number(row, "ram_free_low_mb", "ram_free_mb") or 10**9)
        group["peak_process_private_mb"] = max(group["peak_process_private_mb"],
                                               _number(row, "process_private_peak_mb", "process_private_mb") or 0)
        group["peak_vram_reserved_mb"] = max(group["peak_vram_reserved_mb"], _number(row, "torch_peak_reserved_mb") or 0)
    phases = [row["phase"] for row in rows]
    finished_validation = any(p.startswith("validation epoch") and p.endswith(" end") for p in phases)
    crashed = any(p.startswith("crash") for p in phases)
    start_free = _number(rows[0], "commit_free_mb") or 0
    enough = lowest_free is not None and lowest_free >= margin_mb
    reason = ("it crashed" if crashed else "no training epoch and validation finished" if not finished_validation
              else f"commit came within {lowest_free} MB of the limit" if not enough
              else f"commit stayed at least {lowest_free} MB below the limit")
    return {"passed": enough and finished_validation and not crashed, "reason": reason, "margin_mb": margin_mb,
            "commit_limit_mb": _number(rows[-1], "commit_limit_mb"), "commit_free_at_start_mb": start_free,
            "lowest_commit_free_mb": lowest_free, "peak_commit_mb": peak_committed,
            # How much must be free before starting it again, margin aside. The process's own peak counts as well:
            # the log starts after PyTorch has loaded, and page file growth during a run hides use from the free figure.
            "run_uses_mb": max(start_free - (lowest_free or 0), peak_private, 0), "phases": list(groups.values())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("gate", help="did a run's peak commit stay far enough below the limit?")
    gate.add_argument("log", type=Path)
    gate.add_argument("--margin-mb", type=int, default=1500)
    gate.add_argument("--out", type=Path, help="write the result here as JSON")
    gate.add_argument("--label", default="", help="the settings tested, stored with the result")
    args = p.parse_args(argv)
    summary = gate_summary(read_memory_log(args.log) if args.log.exists() else [], args.margin_mb)
    summary["label"] = args.label
    summary["checked"] = time.strftime("%Y-%m-%d %H:%M")
    for row in summary["phases"]:
        print("{phase:22s} lowest commit free {lowest_commit_free_mb:6d} MB | lowest RAM free {lowest_ram_free_mb:6d} MB | "
              "peak process {peak_process_private_mb:6d} MB | peak VRAM reserved {peak_vram_reserved_mb:6d} MB".format(**row))
    print(f"{'PASS' if summary['passed'] else 'FAIL'}: {summary['reason']} (needs {args.margin_mb} MB)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
