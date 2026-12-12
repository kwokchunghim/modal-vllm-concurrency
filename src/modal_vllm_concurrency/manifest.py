"""The pinned model's expected files and sizes, and checks against what is on disk."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi

from modal_vllm_concurrency import pins

MANIFEST_PATH = Path("configs/model_manifest.json")


def fetch_manifest() -> dict[str, int]:
    """File name -> size in bytes for the pinned revision, from the Hugging Face API."""
    info = HfApi().model_info(pins.MODEL_ID, revision=pins.MODEL_REVISION, files_metadata=True)
    return {file.rfilename: int(file.size or 0) for file in info.siblings or []}


def write_manifest(files: dict[str, int], path: Path = MANIFEST_PATH) -> None:
    document = {"model": pins.MODEL_ID, "revision": pins.MODEL_REVISION, "files": files}
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, int]:
    document = json.loads(path.read_text())
    if (document["model"], document["revision"]) != (pins.MODEL_ID, pins.MODEL_REVISION):
        raise ValueError(f"{path} is for {document['model']}@{document['revision']}, not the pin")
    return {name: int(size) for name, size in document["files"].items()}


def snapshot_subdir() -> str:
    """Where the pinned revision sits inside a Hugging Face cache, such as the Volume."""
    return f"models--{pins.MODEL_ID.replace('/', '--')}/snapshots/{pins.MODEL_REVISION}"


def present_files(snapshot_dir: Path) -> dict[str, int]:
    """File name -> size for a Hugging Face snapshot folder (its files are symlinks)."""
    return {
        path.relative_to(snapshot_dir).as_posix(): path.stat().st_size
        for path in sorted(snapshot_dir.rglob("*"))
        if path.is_file()
    }


def compare_files(expected: dict[str, int], present: dict[str, int]) -> list[str]:
    """Problems found; an empty list means every expected file is present at its size."""
    problems = []
    for name, size in sorted(expected.items()):
        if name not in present:
            problems.append(f"missing: {name}")
        elif present[name] != size:
            problems.append(f"wrong size: {name} is {present[name]} bytes, expected {size}")
    return problems
