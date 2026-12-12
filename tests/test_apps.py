from __future__ import annotations

import json

import pytest

from modal_vllm_concurrency import apps
from modal_vllm_concurrency.apps import AppRow, active_project_apps, parse_app_list

# Shape of `modal app list --json` in modal 1.7.0.
LISTING = json.dumps(
    [
        {
            "app_id": "ap-1",
            "description": "vllm-bench-graphs",
            "state": "deployed",
            "tasks": "1",
            "created_at": "2026-12-12T10:00:00+00:00",
            "stopped_at": None,
        },
        {
            "app_id": "ap-2",
            "description": "vllm-bench-weights",
            "state": "stopped",
            "tasks": "0",
            "created_at": "2026-12-12T09:00:00+00:00",
            "stopped_at": "2026-12-12T09:05:00+00:00",
        },
        {
            "app_id": "ap-3",
            "description": "vllm-bench-snapshot",
            "state": "stopping...",
            "tasks": "1",
            "created_at": "2026-12-12T10:01:00+00:00",
            "stopped_at": None,
        },
        {
            "app_id": "ap-4",
            "description": "someone-elses-app",
            "state": "deployed",
            "tasks": "2",
            "created_at": "2026-12-12T08:00:00+00:00",
            "stopped_at": None,
        },
        {
            "app_id": "ap-5",
            "description": "vllm-bench-eager",
            "state": "ephemeral (detached)",
            "tasks": "1",
            "created_at": "2026-12-12T10:02:00+00:00",
            "stopped_at": None,
        },
    ]
)


def test_parse_app_list_reads_id_name_state_and_task_count() -> None:
    rows = parse_app_list(LISTING)

    assert rows[0] == AppRow(app_id="ap-1", name="vllm-bench-graphs", state="deployed", tasks=1)
    assert len(rows) == 5


def test_active_project_apps_keeps_running_and_stopping_project_apps_only() -> None:
    active = active_project_apps(parse_app_list(LISTING))

    assert [row.app_id for row in active] == ["ap-1", "ap-3", "ap-5"]


def test_active_project_apps_on_empty_listing() -> None:
    assert active_project_apps(parse_app_list("[]")) == []


def test_stop_all_stops_running_project_apps_and_waits_until_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped: list[str] = []
    after_stop = json.dumps([])

    def fake_modal(*args: str) -> str:
        if args[:2] == ("app", "stop"):
            stopped.append(args[-1])
            return ""
        return LISTING if not stopped else after_stop

    monkeypatch.setattr(apps, "_modal", fake_modal)

    remaining = apps.stop_all(timeout_seconds=1, poll_seconds=0)

    assert stopped == ["ap-1", "ap-5"]  # ap-3 is already stopping; ap-4 is not ours
    assert remaining == []


def test_stop_all_reports_apps_still_active_at_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apps, "_modal", lambda *args: "" if args[1] == "stop" else LISTING)

    remaining = apps.stop_all(timeout_seconds=0, poll_seconds=0)

    assert [row.app_id for row in remaining] == ["ap-1", "ap-3", "ap-5"]
