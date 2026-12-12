from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from modal_vllm_concurrency.cli import spend_report
from modal_vllm_concurrency.spend import (
    BudgetExceededError,
    LedgerEntry,
    append_entry,
    billed_for_project,
    check_budget,
    fetch_billed,
    ledger_total,
    read_ledger,
)

WEIGHTS = LedgerEntry("2026-12-12T15:00:00+00:00", 1, "weights download", 0.0105, "2026-12-12")
SMOKE = LedgerEntry("2026-12-12T17:00:00+00:00", 2, "smoke test", 0.2631, "2026-12-12")


def test_run_over_the_per_run_cap_is_refused() -> None:
    with pytest.raises(BudgetExceededError, match=r"\$3.50 exceeds the \$3.00 per-run cap"):
        check_budget(3.50, spent_usd=0, per_run_cap_usd=3, total_cap_usd=25)


def test_run_that_would_break_the_total_cap_is_refused() -> None:
    with pytest.raises(BudgetExceededError, match=r"\$24.00 spent \+ \$1.50 estimate"):
        check_budget(1.50, spent_usd=24, per_run_cap_usd=3, total_cap_usd=25)


def test_run_within_both_caps_is_allowed_including_exactly_at_the_caps() -> None:
    check_budget(0.50, spent_usd=10, per_run_cap_usd=3, total_cap_usd=25)
    check_budget(3.00, spent_usd=22, per_run_cap_usd=3, total_cap_usd=25)


def test_ledger_round_trips_entries_in_order(tmp_path: Path) -> None:
    ledger = tmp_path / "results" / "spend_ledger.jsonl"
    append_entry(WEIGHTS, ledger)
    append_entry(SMOKE, ledger)

    entries = read_ledger(ledger)

    assert entries == [WEIGHTS, SMOKE]
    assert ledger_total(entries) == pytest.approx(0.2736)


def test_missing_ledger_means_nothing_spent(tmp_path: Path) -> None:
    assert read_ledger(tmp_path / "absent.jsonl") == []


def test_corrupt_ledger_line_is_reported_with_its_line_number(tmp_path: Path) -> None:
    ledger = tmp_path / "spend_ledger.jsonl"
    append_entry(WEIGHTS, ledger)
    with ledger.open("a") as stream:
        stream.write('{"run": "half a line"\n')

    with pytest.raises(ValueError, match="line 2 is not a ledger entry"):
        read_ledger(ledger)


def test_billed_cost_counts_only_this_projects_tagged_items() -> None:
    items = [
        {"cost": Decimal("0.0110"), "tags": {"project": "vllm-bench"}},
        {"cost": Decimal("0.2500"), "tags": {"project": "vllm-bench"}},
        {"cost": Decimal("9.9900"), "tags": {"project": "other"}},
        {"cost": Decimal("1.0000"), "tags": {}},
    ]

    assert billed_for_project(items, "vllm-bench") == Decimal("0.2610")


def test_fetch_billed_reads_hourly_intervals_so_todays_runs_appear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Like Modal: complete intervals only, so a run earlier today is missing from daily
    # totals until the day ends, but present in hourly ones.
    def report(*, start: Any, resolution: str = "d", tag_names: Any = None) -> list[Any]:
        if resolution != "h":
            return []
        return [
            {"cost": Decimal("0.0136"), "tags": {"project": "vllm-bench"}},
            {"cost": Decimal("0.0004"), "tags": {"project": "vllm-bench"}},
        ]

    workspace = SimpleNamespace(billing=SimpleNamespace(report=report))
    monkeypatch.setattr("modal.Workspace.from_context", lambda: workspace)

    assert fetch_billed("2026-12-12") == Decimal("0.0140")


def test_spend_report_shows_gap_and_budget_left_from_the_larger_figure() -> None:
    report = spend_report([WEIGHTS, SMOKE], billed_usd=0.30)

    assert "estimated total  $0.2736" in report
    assert "Billed minus estimated  $+0.0264" in report
    assert "Left under the $25 Phase 1 cap  $24.7000" in report
