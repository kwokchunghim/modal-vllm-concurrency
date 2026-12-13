"""Create, store and read the proxy token that authenticates calls to this project's Servers.

Modal Servers require proxy auth by default. The token is created once with `make proxy-token`
and kept only in `.env`, which git ignores. The secret is never printed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modal_vllm_concurrency import pins

ENV_PATH = Path(".env")
ID_VAR = "MODAL_PROXY_TOKEN_ID"
SECRET_VAR = "MODAL_PROXY_TOKEN_SECRET"


class MissingTokenError(RuntimeError):
    """No proxy token in the environment or in `.env`."""


def read_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    """Parse `KEY=VALUE` lines, skipping blanks and `#` comments. No file means no values."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def auth_headers(path: Path = ENV_PATH, environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Headers for an authenticated Server request; environment variables win over `.env`."""
    values = read_env_file(path) | {k: environ[k] for k in (ID_VAR, SECRET_VAR) if k in environ}
    missing = [key for key in (ID_VAR, SECRET_VAR) if not values.get(key)]
    if missing:
        raise MissingTokenError(f"missing {', '.join(missing)}; run `make proxy-token` once")
    return {"Modal-Key": values[ID_VAR], "Modal-Secret": values[SECRET_VAR]}


def store_token(token_id: str, token_secret: str, path: Path = ENV_PATH) -> None:
    """Append the token to `.env` and make the file readable by its owner only."""
    _refuse_if_stored(path)
    existing = path.read_text() if path.exists() else ""
    separator = "" if not existing or existing.endswith("\n") else "\n"
    path.write_text(f"{existing}{separator}{ID_VAR}={token_id}\n{SECRET_VAR}={token_secret}\n")
    path.chmod(0o600)


def ensure_token(path: Path = ENV_PATH) -> tuple[str, str, bool]:
    """Make sure `.env` holds a proxy token allowed in the environment Servers deploy to.

    Creates and stores a token named after the project only if `.env` has none, so re-running
    never makes a second one. Returns (token ID, environment, whether a token was created).
    """
    import modal

    workspace = modal.Workspace.from_context()
    stored_id = read_env_file(path).get(ID_VAR, "")
    created = not stored_id
    if created:
        token = workspace.proxy_tokens.create(name=pins.PROJECT_TAG)
        store_token(token.token_id, token.token_secret, path)  # stored before anything can fail
        stored_id = str(token.token_id)
    environment = _deploy_environment(workspace)
    allowed = {t.token_id for t in workspace.proxy_tokens.list(environment_name=environment)}
    if stored_id not in allowed:
        # On workspaces with role-based access control, a token works only in the
        # environments it is allowed in; elsewhere its requests get 403.
        workspace.proxy_tokens.allow(stored_id, environment)
    return stored_id, environment, created


def _deploy_environment(workspace: Any) -> str:
    """Where `modal deploy` puts apps: the profile's environment, else the workspace default."""
    from modal.config import config

    return str(config.get("environment") or workspace.settings.list().default_environment)


def _refuse_if_stored(path: Path) -> None:
    stored = read_env_file(path)
    if stored.get(ID_VAR) or stored.get(SECRET_VAR):
        raise FileExistsError(f"{path} already holds a proxy token; remove it first to replace it")
