from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from modal_vllm_concurrency.proxy_token import (
    MissingTokenError,
    auth_headers,
    create_token,
    read_env_file,
    store_token,
)

STORED = "MODAL_PROXY_TOKEN_ID=wk-abc\nMODAL_PROXY_TOKEN_SECRET=ws-xyz\n"


def test_headers_come_from_the_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(STORED)

    assert auth_headers(env, environ={}) == {"Modal-Key": "wk-abc", "Modal-Secret": "ws-xyz"}


def test_environment_variables_win_over_the_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(STORED)

    headers = auth_headers(env, environ={"MODAL_PROXY_TOKEN_SECRET": "ws-from-shell"})

    assert headers == {"Modal-Key": "wk-abc", "Modal-Secret": "ws-from-shell"}


def test_missing_secret_is_named(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("MODAL_PROXY_TOKEN_ID=wk-abc\nMODAL_PROXY_TOKEN_SECRET=\n")

    with pytest.raises(MissingTokenError, match="missing MODAL_PROXY_TOKEN_SECRET; run `make"):
        auth_headers(env, environ={})


def test_env_file_skips_comments_and_keeps_equals_signs_in_values(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\n\nA=1\nB = x=y \n")

    assert read_env_file(env) == {"A": "1", "B": "x=y"}
    assert read_env_file(tmp_path / "absent") == {}


def test_store_appends_to_existing_lines_and_restricts_the_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OTHER=1")

    store_token("wk-abc", "ws-xyz", env)

    assert env.read_text() == "OTHER=1\n" + STORED
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_store_fills_in_the_empty_placeholders_from_env_example(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("MODAL_PROXY_TOKEN_ID=\nMODAL_PROXY_TOKEN_SECRET=\n")

    store_token("wk-abc", "ws-xyz", env)

    assert auth_headers(env, environ={}) == {"Modal-Key": "wk-abc", "Modal-Secret": "ws-xyz"}


def test_store_refuses_to_overwrite_a_stored_token(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(STORED)

    with pytest.raises(FileExistsError, match="already holds a proxy token"):
        store_token("wk-new", "ws-new", env)
    assert env.read_text() == STORED


def _fake_workspace(monkeypatch: pytest.MonkeyPatch, created: list[str]) -> None:
    def create(*, name: str) -> Any:
        created.append(name)
        return SimpleNamespace(token_id="wk-new", token_secret="ws-new")

    workspace = SimpleNamespace(proxy_tokens=SimpleNamespace(create=create))
    monkeypatch.setattr("modal.Workspace.from_context", lambda: workspace)


def test_create_names_the_token_after_the_project_and_stores_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[str] = []
    _fake_workspace(monkeypatch, created)
    env = tmp_path / ".env"

    assert create_token(env) == "wk-new"
    assert created == ["vllm-bench"]
    assert auth_headers(env, environ={}) == {"Modal-Key": "wk-new", "Modal-Secret": "ws-new"}


def test_create_refuses_before_making_a_token_when_one_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[str] = []
    _fake_workspace(monkeypatch, created)
    env = tmp_path / ".env"
    env.write_text(STORED)

    with pytest.raises(FileExistsError):
        create_token(env)
    assert created == []
