"""Copy the Server containers' records from the runs Volume into results/runs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from modal.types import FileEntry, FileEntryType

RESULTS_DIR = Path("results/runs")


class ReadableVolume(Protocol):
    def listdir(self, path: str, *, recursive: bool = False) -> list[FileEntry]: ...
    def read_file(self, path: str) -> Any: ...  # yields the file's bytes in chunks


def download(volume: ReadableVolume, dest: Path = RESULTS_DIR) -> list[Path]:
    """Copy every file on the Volume to the same path under `dest`, replacing local copies."""
    copied = []
    for entry in volume.listdir("/", recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        target = dest / entry.path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"".join(volume.read_file(entry.path)))
        copied.append(target)
    return copied


def startup_records(dest: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Every start-up record under `dest`, oldest container first."""
    records = [json.loads(path.read_text()) for path in dest.glob("*/startup.json")]
    return sorted(records, key=lambda record: str(record["started_at"]))
