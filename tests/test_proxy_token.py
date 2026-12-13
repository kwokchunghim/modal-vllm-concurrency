from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from modal_vllm_concurrency.proxy_token import (
    MissingTokenError,
    auth_headers,
    ensure_token,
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


class FakeTokens:
    def __init__(self, allowed: set[str]) -> None:
        self.allowed = allowed
        self.created: list[str] = []
        self.allow_calls: list[tuple[str, str]] = []

    def create(self, *, name: str) -> Any:
        self.created.append(name)
        return SimpleNamespace(token_id="wk-new", token_secret="ws-new")

    def list(self, environment_name: str | None = None) -> list[Any]:
        return [SimpleNamespace(token_id=token_id) for token_id in self.allowed]

    def allow(self, token_id: str, environment_name: str) -> None:
        self.allow_calls.append((token_id, environment_name))
        self.allowed.add(token_id)


def _fake_workspace(
    monkeypatch: pytest.MonkeyPatch, allowed: set[str], profile_environment: str | None = None
) -> FakeTokens:
    tokens = FakeTokens(allowed)
    settings = SimpleNamespace(list=lambda: SimpleNamespace(default_environment="main"))
    workspace = SimpleNamespace(proxy_tokens=tokens, settings=settings)
    monkeypatch.setattr("modal.Workspace.from_context", lambda: workspace)
    monkeypatch.setattr("modal.config.config.get", lambda *_args, **_kwargs: profile_environment)
    return tokens


def test_fresh_setup_creates_stores_and_allows_the_token_in_the_deploy_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _fake_workspace(monkeypatch, allowed=set())
    env = tmp_path / ".env"

    assert ensure_token(env) == ("wk-new", "main", True)
    assert tokens.created == ["vllm-bench"]
    assert tokens.allow_calls == [("wk-new", "main")]
    assert auth_headers(env, environ={}) == {"Modal-Key": "wk-new", "Modal-Secret": "ws-new"}


def test_rerun_creates_nothing_and_allows_the_stored_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _fake_workspace(monkeypatch, allowed=set())
    env = tmp_path / ".env"
    env.write_text(STORED)

    assert ensure_token(env) == ("wk-abc", "main", False)
    assert tokens.created == []
    assert tokens.allow_calls == [("wk-abc", "main")]
    assert env.read_text() == STORED


def test_rerun_with_an_allowed_token_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _fake_workspace(monkeypatch, allowed={"wk-abc"})
    env = tmp_path / ".env"
    env.write_text(STORED)

    assert ensure_token(env) == ("wk-abc", "main", False)
    assert tokens.created == []
    assert tokens.allow_calls == []


def test_the_profiles_environment_wins_over_the_workspace_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _fake_workspace(monkeypatch, allowed=set(), profile_environment="dev")

    ensure_token(tmp_path / ".env")

    assert tokens.allow_calls == [("wk-new", "dev")]
