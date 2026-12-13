from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest

from modal_vllm_concurrency import cli
from modal_vllm_concurrency import client as client_module
from modal_vllm_concurrency.client import Ready
from modal_vllm_concurrency.planned_runs import planned_run
from modal_vllm_concurrency.spend import BudgetExceededError, LedgerEntry, append_entry, read_ledger


def test_pins_fails_when_installed_modal_differs_from_pin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "version", lambda _package: "1.5.4")

    assert cli.main(["pins"]) == 1
    assert '"modal_installed": "1.5.4"' in capsys.readouterr().out


def test_pins_passes_when_installed_modal_matches_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "version", lambda _package: "1.7.0")

    assert cli.main(["pins"]) == 0


def _workspace_with_rates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "configs").mkdir()
    shutil.copy(Path("configs/rates.json"), tmp_path / "configs" / "rates.json")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "results" / "spend_ledger.jsonl"


def test_approve_logs_the_planned_estimate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _workspace_with_rates(tmp_path, monkeypatch)

    entry = cli.approve_run("weights-download")

    assert entry.run == "weights-download"
    assert entry.stage == 1
    assert entry.estimate_usd == pytest.approx(0.0105, abs=1e-4)
    assert read_ledger(ledger) == [entry]


def test_approve_refuses_over_budget_and_logs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _workspace_with_rates(tmp_path, monkeypatch)
    spent = LedgerEntry("2026-12-12T10:00:00+00:00", 4, "probe-b", 24.995, "2026-12-12")
    append_entry(spent, ledger)

    with pytest.raises(BudgetExceededError, match="total cap"):
        cli.approve_run("weights-download")
    assert read_ledger(ledger) == [spent]


def test_unknown_planned_run_is_rejected() -> None:
    with pytest.raises(ValueError, match="no planned run 'weights'"):
        planned_run("weights")


def _fake_probe_server(failing_id: str | None = None) -> httpx.MockTransport:
    """Streams 2 tokens per request; the request whose ID contains `failing_id` gets
    vLLM's mid-stream error instead."""

    def handle(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["prompt"]
        token = {"choices": [{"index": 0, "text": "x"}], "usage": None}
        usage = {"prompt_tokens": 30, "completion_tokens": 2}
        if failing_id and failing_id in prompt.split("]")[0]:
            events = [token, {"error": {"message": "EngineCore died"}}]
        else:
            events = [token, token, {"choices": [], "usage": usage}]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    return httpx.MockTransport(handle)


def _offline_probe(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def approve(key: str) -> LedgerEntry:
        calls.append(f"approve {key}")
        return LedgerEntry(at="t", stage=2, run=key, estimate_usd=0.26, rates_fetched_on="d")

    def ready(*_args: object, **_kwargs: object) -> Ready:
        calls.append("wait")
        return Ready(seconds=1.0, polls=1)

    monkeypatch.setattr(cli, "approve_run", approve)
    monkeypatch.setattr(cli, "auth_headers", lambda: {})
    monkeypatch.setattr(client_module, "server_url", lambda: "https://example.modal.run")
    monkeypatch.setattr(client_module, "wait_until_ready", ready)
    return calls


def test_probe_saves_every_request_of_every_round_with_unique_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _offline_probe(monkeypatch)

    status = cli.run_probe(
        [2, 2], max_tokens=2, results_dir=tmp_path, transport=_fake_probe_server()
    )

    rows = [
        json.loads(line)
        for line in next(tmp_path.glob("*/requests.jsonl")).read_text().splitlines()
    ]
    ids = [row["request_id"] for row in rows]
    assert status == 0
    assert calls == ["approve boot", "wait"]
    assert [row["concurrency"] for row in rows] == [2, 2, 2, 2]
    assert len(set(ids)) == 4
    assert [request_id.split("-", 1)[1] for request_id in ids] == [
        "r1-n2-00",
        "r1-n2-01",
        "r2-n2-00",
        "r2-n2-01",
    ]


def test_probe_keeps_a_failed_request_and_exits_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _offline_probe(monkeypatch)
    server = _fake_probe_server(failing_id="r1-n2-01")

    status = cli.run_probe([2], max_tokens=2, results_dir=tmp_path, transport=server)

    rows = [
        json.loads(line)
        for line in next(tmp_path.glob("*/requests.jsonl")).read_text().splitlines()
    ]
    assert status == 1
    assert [row["error"] for row in rows] == [
        None,
        "error from vLLM mid-stream: EngineCore died",
    ]


@pytest.mark.parametrize("bad", ["0", "-2", "1,4,16"])
def test_a_bad_n_stops_before_the_budget_check(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _offline_probe(monkeypatch)

    with pytest.raises(SystemExit):
        cli.main(["probe", "--n", bad])

    assert calls == []
