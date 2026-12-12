"""Shared helpers: logging, CPU allocation, JSON I/O, seeds and environment reporting."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import sys
import time
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

LOGGER_NAME = "sleep_ubm"

# Distribution names (pip) of the packages recorded with every run.
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "mne", "edfio", "matplotlib", "joblib",
            "PyYAML", "torch", "universal-brain", "yasa", "lightgbm")


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Log to stdout and, optionally, to a file (appending across runs)."""
    logger = get_logger()
    logger.setLevel(level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Worker processes to use. ``-1`` means all CPUs allocated to this job (SLURM-aware)."""
    if n_jobs is not None and n_jobs > 0:
        return int(n_jobs)
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if slurm.isdigit() and int(slurm) > 0:
        return int(slurm)
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def stable_seed(*parts: object) -> int:
    """A reproducible 32-bit seed from strings and numbers (Python's ``hash`` is salted)."""
    value = 0
    for part in parts:
        value = zlib.crc32(str(part).encode(), value)
    return value


class _JSONEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_json(path: Path, obj: Any) -> None:
    """Write JSON atomically (a job killed mid-write never leaves a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    tmp.write_text(json.dumps(obj, indent=2, cls=_JSONEncoder) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz(path: Path, compressed: bool = False, **arrays: Any) -> None:
    """Write an .npz atomically, so a cache file that exists is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    with open(tmp, "wb") as handle:
        (np.savez_compressed if compressed else np.savez)(handle, **arrays)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def timed(label: str) -> Iterator[None]:
    """Log the start and the wall-clock duration of a block."""
    logger = get_logger()
    logger.info("%s ...", label)
    start = time.perf_counter()
    yield
    logger.info("%s: done in %.1f s", label, time.perf_counter() - start)


def environment_info(check_gpu: bool = False) -> dict[str, str]:
    """Versions of Python and the packages used, for the run record.

    Only the OS and the CPU architecture are recorded: the kernel build or host name of a
    shared cluster does not help to reproduce the results and is better not published.
    """
    info = {"python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}"}
    for name in PACKAGES:
        try:
            info[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info[name] = "not installed"
    if check_gpu and info["torch"] != "not installed":
        try:
            import torch

            info["gpu"] = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
                           else "none visible (CPU only)")
        except Exception as exc:  # pragma: no cover - depends on the cluster
            info["gpu"] = f"unknown ({type(exc).__name__})"
    return info
