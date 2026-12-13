from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from modal.types import FileEntry, FileEntryType

from modal_vllm_concurrency.runs import download, startup_records


class FakeVolume:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def listdir(self, path: str, *, recursive: bool = False) -> list[FileEntry]:
        assert (path, recursive) == ("/", True)
        folders = {name.split("/")[0] for name in self.files}
        entries = [FileEntry(name, FileEntryType.DIRECTORY, 0, 0) for name in sorted(folders)]
        entries += [
            FileEntry(name, FileEntryType.FILE, 0, len(data)) for name, data in self.files.items()
        ]
        return entries

    def read_file(self, path: str) -> Iterator[bytes]:
        data = self.files[path]
        yield data[:5]
        yield data[5:]


def startup_json(task_id: str, started_at: str) -> bytes:
    return json.dumps({"task_id": task_id, "started_at": started_at}).encode()


def test_download_copies_files_to_the_same_paths_and_replaces_old_copies(tmp_path: Path) -> None:
    old = tmp_path / "ta-01" / "startup.json"
    old.parent.mkdir()
    old.write_text("stale")
    volume = FakeVolume({"ta-01/startup.json": startup_json("ta-01", "2026-12-13T12:08:08")})

    copied = download(volume, tmp_path)

    assert copied == [old]
    assert json.loads(old.read_text())["task_id"] == "ta-01"


def test_startup_records_come_back_oldest_container_first(tmp_path: Path) -> None:
    volume = FakeVolume(
        {
            "ta-b/startup.json": startup_json("ta-b", "2026-12-13T13:00:00"),
            "ta-a/startup.json": startup_json("ta-a", "2026-12-13T14:00:00"),
            "ta-c/startup.json": startup_json("ta-c", "2026-12-13T12:00:00"),
        }
    )
    download(volume, tmp_path)

    assert [record["task_id"] for record in startup_records(tmp_path)] == ["ta-c", "ta-b", "ta-a"]
