"""The downloader against a fake 'remote' folder served through file:// URLs (no network)."""

from __future__ import annotations

import hashlib

import pytest

from sleep_ubm import download as dl


def _remote(tmp_path):
    base = tmp_path / "remote" / "hmc-sleep-staging" / "1.1"
    files = {"recordings/SN001.edf": b"psg-1" * 100, "recordings/SN001_sleepscoring.txt": b"a",
             "recordings/SN002.edf": b"psg-2" * 100, "recordings/SN002_sleepscoring.txt": b"b",
             "recordings/SN002_sleepscoring.edf": b"c", "LICENSE.txt": b"license"}
    lines = []
    for rel, data in files.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()} {rel}")
    (base / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return (tmp_path / "remote").as_uri(), files


def test_download_lock_is_removed_even_after_an_error(tmp_path):
    root = tmp_path / "data"
    with pytest.raises(OSError, match="disk full"):
        with dl.download_lock(root) as lock:
            assert lock.exists() and "process" in lock.read_text()
            with pytest.raises(RuntimeError, match="has not finished"):
                dl.check_no_download(root)
            raise OSError("disk full")
    assert not (root / dl.LOCK_NAME).exists()
    dl.check_no_download(root)  # no download under way: nothing to report


def test_parse_sha256sums():
    text = f"{'a' * 64}  recordings/SN001.edf\n{'b' * 64} *SC-subjects.xls\nnot a line\n"
    assert dl.parse_sha256sums(text) == {"recordings/SN001.edf": "a" * 64,
                                         "SC-subjects.xls": "b" * 64}


def test_select_files_keeps_needed_files_of_the_first_nights():
    files = {"recordings/SN001.edf": None, "recordings/SN001_sleepscoring.txt": None,
             "recordings/SN002.edf": None, "LICENSE.txt": None}
    assert list(dl.select_files("hmc", files, max_nights=1)) == [
        "recordings/SN001.edf", "recordings/SN001_sleepscoring.txt"]


def test_download_verifies_and_resumes(tmp_path, monkeypatch):
    base, files = _remote(tmp_path)
    monkeypatch.setattr(dl, "WEB", base)
    dest = tmp_path / "data" / "hmc"
    counts = dl.download("hmc", dest, base_url=base, workers=2)
    assert counts == {"verified": 0, "downloaded": 5}
    assert (dest / "recordings" / "SN002.edf").read_bytes() == files["recordings/SN002.edf"]
    assert not (dest / "LICENSE.txt").exists()
    assert dl.download("hmc", dest, base_url=base) == {"verified": 5, "downloaded": 0}
    (dest / "recordings" / "SN001.edf").write_bytes(b"corrupted")  # changed file: re-fetched
    assert dl.download("hmc", dest, base_url=base)["downloaded"] == 1


def test_checksum_mismatch_is_an_error(tmp_path, monkeypatch):
    base, _ = _remote(tmp_path)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    target = tmp_path / "x.edf"
    url = f"{base}/hmc-sleep-staging/1.1/recordings/SN001.edf"
    with pytest.raises(RuntimeError, match="could not download"):
        dl.fetch(url, target, "0" * 64, retries=2)
    assert not target.exists()
