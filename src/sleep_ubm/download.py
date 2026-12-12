"""Download open PhysioNet datasets with checksum verification and resumable transfers.

Files come from PhysioNet's open-data bucket (the same files as physionet.org/files/...). The
list of files and their SHA-256 checksums is read from the project's ``SHA256SUMS.txt``;
every file is verified after download, and a re-run skips files that are already verified
and resumes partial ones.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sleep_ubm.utils import get_logger

S3 = "https://physionet-open.s3.amazonaws.com"
WEB = "https://physionet.org/files"
USER_AGENT = "sleep-staging-ubm-downloader/0.1 (research code)"
LOCK_NAME = ".download-in-progress"


@contextmanager
def download_lock(root: Path) -> Iterator[Path]:
    """Mark the data folder ``root`` while ``sleep-ubm prepare`` downloads into it, so that an
    analysis started meanwhile stops instead of using whichever nights are already there."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / LOCK_NAME
    lock.write_text(f"process {os.getpid()} on {socket.gethostname()}, started "
                    f"{dt.datetime.now():%Y-%m-%d %H:%M}\n", encoding="utf-8")
    try:
        yield lock
    finally:
        lock.unlink(missing_ok=True)


def check_no_download(root: Path) -> None:
    """Raise if a download into ``root`` is under way (or was interrupted)."""
    lock = Path(root) / LOCK_NAME
    if lock.exists():
        started = lock.read_text(encoding="utf-8", errors="replace").strip()
        raise RuntimeError(
            f"A download into {root} has not finished ({started}). Start the analysis once "
            "it has: hpc/prepare.sh then prints 'Data ready'. If no download is running any "
            f"more, it was interrupted: run 'sleep-ubm prepare' again (or delete {lock}).")


@dataclass(frozen=True)
class Dataset:
    project: str
    version: str
    patterns: tuple[str, ...]
    night_pattern: str
    size_note: str


DATASETS = {
    "hmc": Dataset("hmc-sleep-staging", "1.1",
                   (r"^recordings/SN\d{3}\.edf$", r"^recordings/SN\d{3}_sleepscoring\.(txt|edf)$"),
                   r"SN\d{3}", "about 17 GB for all 151 nights"),
    "sleepedf": Dataset("sleep-edfx", "1.0.0",
                        (r"^sleep-cassette/SC4\d{3}[A-Z0-9]{2}-(PSG|Hypnogram)\.edf$",
                         r"^SC-subjects\.xls$"),
                        r"SC4\d{3}", "about 7.6 GB for the 153 sleep-cassette nights"),
}


def parse_sha256sums(text: str) -> dict[str, str]:
    """``{relative path: sha256}`` from a ``sha256sum``-style listing."""
    out = {}
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            out[parts[1].lstrip("*").strip()] = parts[0].lower()
    return out


def _open(url: str, headers: dict[str, str] | None = None, timeout: float = 60):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def _list_s3(base_url: str, prefix: str) -> dict[str, str | None]:
    """Fallback file listing from the bucket index (no checksums)."""
    files: dict[str, str | None] = {}
    token = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"{base_url}/?list-type=2&prefix={prefix}/"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        with _open(url) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall("s3:Contents", ns):
            key = item.findtext("s3:Key", default="", namespaces=ns)
            files[key[len(prefix) + 1:]] = None
        token = root.findtext("s3:NextContinuationToken", default=None, namespaces=ns)
        if not token:
            return files


def remote_files(name: str, base_url: str = S3) -> tuple[str, dict[str, str | None]]:
    """Base URL of the dataset version and its files with checksums (when published)."""
    ds = DATASETS[name]
    prefix = f"{ds.project}/{ds.version}"
    for base in (base_url, WEB):
        url = f"{base}/{prefix}"
        try:
            with _open(f"{url}/SHA256SUMS.txt") as resp:
                sums = parse_sha256sums(resp.read().decode("utf-8", errors="replace"))
            if sums:
                return url, dict(sums)
        except (urllib.error.URLError, OSError) as exc:
            get_logger().warning("No checksum list at %s (%s)", url, exc)
    get_logger().warning("Falling back to the bucket listing (files are not checksum-verified)")
    return f"{base_url}/{prefix}", dict(_list_s3(base_url, prefix))


def select_files(name: str, files: dict[str, str | None],
                 max_nights: int | None = None) -> dict[str, str | None]:
    """The files the analysis needs, optionally only those of the first ``max_nights`` nights."""
    ds = DATASETS[name]
    wanted = {p: s for p, s in files.items() if any(re.search(rx, p) for rx in ds.patterns)}
    if max_nights:
        nights = sorted({m.group(0) for p in wanted if (m := re.search(ds.night_pattern, p))})
        keep = set(nights[:max_nights])
        wanted = {p: s for p, s in wanted.items()
                  if not (m := re.search(ds.night_pattern, p)) or m.group(0) in keep}
    return dict(sorted(wanted.items()))


def sha256(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Manifest:
    """Remembers verified files (size + modification time) so re-runs skip re-hashing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def is_verified(self, rel: str, file: Path, checksum: str | None) -> bool:
        entry = self.data.get(rel)
        if not entry or not file.exists():
            return False
        stat = file.stat()
        return (entry["size"] == stat.st_size and entry["mtime_ns"] == stat.st_mtime_ns
                and entry.get("sha256") == checksum)

    def mark(self, rel: str, file: Path, checksum: str | None) -> None:
        stat = file.stat()
        with self.lock:
            self.data[rel] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                              "sha256": checksum}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)


def fetch(url: str, dest: Path, checksum: str | None, retries: int = 6) -> None:
    """Download ``url`` to ``dest`` (resuming a ``.part`` file) and verify its checksum."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            done = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with _open(url, headers, timeout=120) as resp:
                status = getattr(resp, "status", None)
                with open(part, "ab" if done and status == 206 else "wb") as handle:
                    shutil.copyfileobj(resp, handle, 1 << 20)
            if checksum and sha256(part) != checksum:
                part.unlink()
                raise OSError(f"checksum mismatch for {dest.name}")
            part.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # range not satisfiable: restart cleanly
                part.unlink()
            elif exc.code in (403, 404):
                raise
            error = exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            error = exc
        wait = min(60, 2 ** attempt)
        get_logger().warning("%s: %s; retrying in %d s", dest.name, error, wait)
        time.sleep(wait)
    raise RuntimeError(f"could not download {url} after {retries} attempts")


def download(name: str, dest: Path, max_nights: int | None = None, workers: int = 4,
             base_url: str = S3) -> dict[str, int]:
    """Download (or complete) dataset ``name`` into ``dest``; returns counts per outcome."""
    logger = get_logger()
    url, files = remote_files(name, base_url)
    wanted = select_files(name, files, max_nights)
    if not wanted:
        raise RuntimeError(f"no {name} files found at {url}")
    dest.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(dest / ".verified.json")
    counts = {"verified": 0, "downloaded": 0}
    todo = []
    for rel, checksum in wanted.items():
        target = dest / rel
        if manifest.is_verified(rel, target, checksum):
            counts["verified"] += 1
        elif target.exists() and checksum and sha256(target) == checksum:
            manifest.mark(rel, target, checksum)
            counts["verified"] += 1
        else:
            todo.append((rel, checksum))
    logger.info("%s: %d files needed, %d already verified, %d to download (%s)", name,
                len(wanted), counts["verified"], len(todo), DATASETS[name].size_note)

    def one(rel: str, checksum: str | None) -> str:
        fetch(f"{url}/{rel}", dest / rel, checksum)
        manifest.mark(rel, dest / rel, checksum)
        return rel

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, rel, checksum) for rel, checksum in todo]
        for i, future in enumerate(as_completed(futures), 1):
            rel = future.result()
            counts["downloaded"] += 1
            if i % 10 == 0 or i == len(futures):
                logger.info("%s: %d/%d downloaded (last: %s)", name, i, len(futures), rel)
    return counts
