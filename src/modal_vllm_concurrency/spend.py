"""Spend guard and ledger: refuse runs over budget, record estimates, compare to the bill."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import modal

from modal_vllm_concurrency import pins

LEDGER_PATH = Path("results/spend_ledger.jsonl")


class BudgetExceededError(Exception):
    """A run's estimate would break the per-run cap or the phase total."""


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    at: str  # UTC ISO timestamp when the run was approved
    stage: int
    run: str
    estimate_usd: float
    rates_fetched_on: str


def check_budget(
    estimate_usd: float,
    spent_usd: float,
    *,
    per_run_cap_usd: float = pins.PER_RUN_CAP_USD,
    total_cap_usd: float = pins.PHASE1_CAP_USD,
) -> None:
    if estimate_usd > per_run_cap_usd:
        raise BudgetExceededError(
            f"estimate ${estimate_usd:.2f} exceeds the ${per_run_cap_usd:.2f} per-run cap"
        )
    if spent_usd + estimate_usd > total_cap_usd:
        raise BudgetExceededError(
            f"${spent_usd:.2f} spent + ${estimate_usd:.2f} estimate exceeds "
            f"the ${total_cap_usd:.2f} total cap"
        )


def append_entry(entry: LedgerEntry, path: Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(asdict(entry)) + "\n")


def read_ledger(path: Path = LEDGER_PATH) -> list[LedgerEntry]:
    """Every entry; a line that does not parse is an error, never silently skipped."""
    if not path.exists():
        return []
    entries = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(LedgerEntry(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(f"{path} line {number} is not a ledger entry: {error}") from error
    return entries


def ledger_total(entries: Iterable[LedgerEntry]) -> float:
    return sum(entry.estimate_usd for entry in entries)


def billed_for_project(items: Iterable[Any], project: str = pins.PROJECT_TAG) -> Decimal:
    """Sum billing-report items whose `project` tag matches."""
    return sum(
        (Decimal(item["cost"]) for item in items if item["tags"].get("project") == project),
        Decimal(0),
    )


def fetch_billed(since: str = pins.PROJECT_START) -> Decimal:
    """Modal's billed cost for this project's tagged apps since a UTC date.

    Modal reports complete intervals only, so hourly resolution is needed for today's runs
    to appear; the current hour shows up once it ends.
    """
    start = datetime.fromisoformat(since).replace(tzinfo=UTC)
    report = modal.Workspace.from_context().billing.report(
        start=start, resolution="h", tag_names=["project"]
    )
    return billed_for_project(report)
