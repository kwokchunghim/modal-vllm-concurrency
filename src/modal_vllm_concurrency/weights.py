"""Copy the pinned model into a Modal Volume once, then check it with internet access off.

Run through `make weights` and `make weights-verify`, which check the budget first.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import modal

from modal_vllm_concurrency import pins
from modal_vllm_concurrency.manifest import compare_files, load_manifest, present_files
from modal_vllm_concurrency.planned_runs import CPU_JOB

app = modal.App(f"{pins.APP_PREFIX}-weights", tags={"project": pins.PROJECT_TAG, "stage": "1"})

hf_cache = modal.Volume.from_name(pins.HF_VOLUME, create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"huggingface_hub[hf_xet]=={pins.HF_HUB_VERSION}")
    .env({"HF_HUB_CACHE": pins.HF_CACHE_DIR, "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("modal_vllm_concurrency")
)

resources: dict[str, Any] = {
    "image": image,
    "cpu": CPU_JOB.cpu_cores,
    "memory": int(CPU_JOB.memory_gib * 1024),
    "volumes": {pins.HF_CACHE_DIR: hf_cache},
}


def _snapshot_dir() -> Path:
    repo_folder = "models--" + pins.MODEL_ID.replace("/", "--")
    return Path(pins.HF_CACHE_DIR, repo_folder, "snapshots", pins.MODEL_REVISION)


def _summary(path: Path, started: float, status: str) -> dict[str, Any]:
    present = present_files(path)
    return {
        "status": status,
        "path": str(path),
        "files": len(present),
        "gigabytes": round(sum(present.values()) / 1e9, 3),
        "seconds": round(time.monotonic() - started, 1),
    }


@app.function(timeout=30 * 60, **resources)
def download(expected: dict[str, int]) -> dict[str, Any]:
    """Download the pinned revision into the Volume; a complete copy is left untouched."""
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    existing = _snapshot_dir()
    if existing.exists() and not compare_files(expected, present_files(existing)):
        return _summary(existing, started, "already complete, nothing downloaded")

    path = Path(snapshot_download(pins.MODEL_ID, revision=pins.MODEL_REVISION))
    hf_cache.commit()
    problems = compare_files(expected, present_files(path))
    if problems:
        raise RuntimeError("download incomplete: " + "; ".join(problems))
    return _summary(path, started, "downloaded")


@app.function(timeout=5 * 60, env={"HF_HUB_OFFLINE": "1"}, **resources)
def verify(expected: dict[str, int]) -> dict[str, Any]:
    """Resolve the model from the Volume alone, as vLLM will, and check every file's size."""
    from huggingface_hub import snapshot_download

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    started = time.monotonic()
    path = Path(snapshot_download(pins.MODEL_ID, revision=pins.MODEL_REVISION))
    problems = compare_files(expected, present_files(path))
    if problems:
        raise RuntimeError("volume check failed: " + "; ".join(problems))
    return _summary(path, started, "verified offline")


@app.local_entrypoint()
def download_main() -> None:
    print(download.remote(load_manifest()))


@app.local_entrypoint()
def verify_main() -> None:
    print(verify.remote(load_manifest()))
