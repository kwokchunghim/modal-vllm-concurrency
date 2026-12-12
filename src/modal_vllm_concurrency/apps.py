"""Find and stop this project's Modal Apps, using the `modal app list --json` output."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass

from modal_vllm_concurrency.pins import APP_PREFIX

# State labels printed by `modal app list` (modal 1.7.0) for apps that no longer run.
_INACTIVE_STATES = frozenset({"stopped", "disabled"})
_STOPPING_STATE = "stopping..."


@dataclass(frozen=True, slots=True)
class AppRow:
    app_id: str
    name: str
    state: str
    tasks: int


def parse_app_list(raw_json: str) -> list[AppRow]:
    """Parse `modal app list --json`, where `description` holds the App name."""
    return [
        AppRow(
            app_id=str(row["app_id"]),
            name=str(row["description"]),
            state=str(row["state"]),
            tasks=int(row["tasks"]),
        )
        for row in json.loads(raw_json)
    ]


def active_project_apps(rows: list[AppRow], prefix: str = APP_PREFIX) -> list[AppRow]:
    """Apps of this project that are deployed, running or still stopping."""
    return [
        row for row in rows if row.name.startswith(prefix) and row.state not in _INACTIVE_STATES
    ]


def _modal(*args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "modal", *args], check=True, capture_output=True, text=True
    )
    return result.stdout


def list_active() -> list[AppRow]:
    return active_project_apps(parse_app_list(_modal("app", "list", "--json")))


def stop_all(timeout_seconds: float = 60.0, poll_seconds: float = 3.0) -> list[AppRow]:
    """Stop every active project app; return whatever is still active at the timeout."""
    for row in list_active():
        if row.state != _STOPPING_STATE:
            _modal("app", "stop", "--yes", row.app_id)
    deadline = time.monotonic() + timeout_seconds
    remaining = list_active()
    while remaining and time.monotonic() < deadline:
        time.sleep(poll_seconds)
        remaining = list_active()
    return remaining
