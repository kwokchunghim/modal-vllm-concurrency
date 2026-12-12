from __future__ import annotations

import json
from pathlib import Path

import pytest

from modal_vllm_concurrency.manifest import (
    compare_files,
    load_manifest,
    present_files,
    snapshot_subdir,
)

EXPECTED = {"config.json": 728, "model-00001-of-00005.safetensors": 3996250744}


def test_complete_copy_has_no_problems() -> None:
    assert compare_files(EXPECTED, dict(EXPECTED)) == []


def test_missing_file_is_named() -> None:
    present = {"config.json": 728}

    assert compare_files(EXPECTED, present) == ["missing: model-00001-of-00005.safetensors"]


def test_wrong_size_is_named_with_both_sizes() -> None:
    present = {**EXPECTED, "config.json": 700}

    assert compare_files(EXPECTED, present) == [
        "wrong size: config.json is 700 bytes, expected 728"
    ]


def test_present_files_follows_hugging_face_symlinks_to_blob_sizes(tmp_path: Path) -> None:
    # Hugging Face cache layout: snapshots/<rev>/<file> -> ../../blobs/<hash>
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    (snapshot / "sub").mkdir(parents=True)
    (blobs / "a").write_bytes(b"x" * 728)
    (blobs / "b").write_bytes(b"y" * 10)
    (snapshot / "config.json").symlink_to(blobs / "a")
    (snapshot / "sub" / "nested.json").symlink_to(blobs / "b")

    assert present_files(snapshot) == {"config.json": 728, "sub/nested.json": 10}


def test_committed_manifest_matches_the_pinned_model() -> None:
    files = load_manifest()

    assert len(files) == 15
    assert len([name for name in files if name.endswith(".safetensors")]) == 5
    assert sum(files.values()) == 16_397_461_266  # 16.4 GB


def test_manifest_for_another_revision_is_rejected(tmp_path: Path) -> None:
    other = tmp_path / "manifest.json"
    other.write_text(json.dumps({"model": "Qwen/Qwen3-8B", "revision": "old", "files": {}}))

    with pytest.raises(ValueError, match="not the pin"):
        load_manifest(other)


def test_snapshot_subdir_is_the_pinned_revision_in_hugging_face_cache_layout() -> None:
    assert snapshot_subdir() == (
        "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
    )
