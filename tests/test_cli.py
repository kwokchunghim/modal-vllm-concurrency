from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from modal_vllm_concurrency import cli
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
