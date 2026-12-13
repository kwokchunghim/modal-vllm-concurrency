"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx
import modal

from modal_vllm_concurrency import apps, client, latency, pins, runs, smoke
from modal_vllm_concurrency.cost import hourly_cost, storage_cost
from modal_vllm_concurrency.counters import format_samples, load_samples
from modal_vllm_concurrency.manifest import fetch_manifest, write_manifest
from modal_vllm_concurrency.phases import format_record
from modal_vllm_concurrency.planned_runs import GPU_CONTAINER, PHASE1_RUNS, planned_run
from modal_vllm_concurrency.proxy_token import auth_headers, ensure_token
from modal_vllm_concurrency.rates import Rates, load_rates, refresh_rates
from modal_vllm_concurrency.spend import (
    LedgerEntry,
    append_entry,
    check_budget,
    fetch_billed,
    ledger_total,
    read_ledger,
)

# Qwen3-8B safetensors plus tokenizer: 16.4 GB = 15.3 GiB.
MODEL_STORAGE_GIB = 15.3
PROBES_DIR = Path("results/probes")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modal-vllm-concurrency")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("pins", help="print pinned versions; fail if modal differs")
    subcommands.add_parser("ps", help="list this project's active Modal apps")
    subcommands.add_parser("stop", help="stop this project's Modal apps and confirm")
    subcommands.add_parser("rates", help="refresh configs/rates.json from Modal's live prices")
    subcommands.add_parser("cost", help="print rates and Phase 1 cost estimates")
    subcommands.add_parser("spend", help="print the spend ledger next to Modal's bill")
    approve = subcommands.add_parser("approve", help="budget-check a planned run and log it")
    approve.add_argument("run", help="planned run key, e.g. weights-download")
    subcommands.add_parser("manifest", help="refresh configs/model_manifest.json from Hugging Face")
    ask_parser = subcommands.add_parser("ask", help="wait for the Server, then send one prompt")
    ask_parser.add_argument("--prompt", default="Explain what a KV cache is in one sentence.")
    subcommands.add_parser("proxy-token", help="create the Server proxy token once; allow it")
    subcommands.add_parser("runs", help="copy container records home; print each container")
    subcommands.add_parser("smoke", help="the Stage 2 acceptance test (after approve and deploy)")
    probe = subcommands.add_parser("probe", help="budget-check, then concurrent streams")
    probe.add_argument("--n", type=positive_int, nargs="+", default=[4], help="requests per round")
    probe.add_argument("--max-tokens", type=positive_int, default=128, help="tokens per request")
    return parser


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, not {value}")
    return value


def pins_report() -> dict[str, str]:
    return {
        "modal_pinned": pins.MODAL_VERSION,
        "modal_installed": version("modal"),
        "vllm": pins.VLLM_VERSION,
        "model": f"{pins.MODEL_ID}@{pins.MODEL_REVISION}",
        "gpu": pins.GPU,
        "app_prefix": pins.APP_PREFIX,
    }


def cost_report(rates: Rates) -> str:
    gpu = rates.gpu_hour_cost(pins.GPU)
    lines = [
        f"Rates fetched {rates.fetched_on} (configs/rates.json)",
        f"  GPU {pins.GPU}: ${gpu:.4f}/h",
        f"  CPU: ${rates.cpu_core_hour:.4f}/core/h   memory: ${rates.mem_gib_hour:.4f}/GiB/h",
        f"  GPU container ({pins.GPU} + {pins.GPU_CPU_CORES:g} cores + "
        f"{pins.GPU_MEMORY_GIB:g} GiB): ${hourly_cost(GPU_CONTAINER, rates):.4f}/h",
        "",
        "Phase 1 planned runs (estimates, before retries):",
    ]
    total = 0.0
    for run in PHASE1_RUNS:
        estimate = run.estimate(rates) * run.repeats
        total += estimate
        lines.append(f"  stage {run.stage}  ${estimate:7.4f}  {run.name}")
    storage = storage_cost(MODEL_STORAGE_GIB, 1, rates)
    total += storage
    lines.append(f"  storage  ${storage:7.4f}  model on a Volume, per month kept")
    lines.append(f"  total    ${total:7.4f}  of the ${pins.PHASE1_CAP_USD:g} Phase 1 cap")
    return "\n".join(lines)


def spend_report(entries: list[LedgerEntry], billed_usd: float) -> str:
    estimated = ledger_total(entries)
    lines = [f"Ledger (results/spend_ledger.jsonl): {len(entries)} run(s)"]
    lines += [
        f"  {entry.at[:16]}  stage {entry.stage}  ${entry.estimate_usd:7.4f}  {entry.run}"
        for entry in entries
    ]
    lines += [
        f"  estimated total  ${estimated:.4f}",
        f"Modal billed (project tag, since {pins.PROJECT_START}; lags ~1 h)  ${billed_usd:.4f}",
        f"Billed minus estimated  ${billed_usd - estimated:+.4f}",
        f"Left under the ${pins.PHASE1_CAP_USD:g} Phase 1 cap  "
        f"${pins.PHASE1_CAP_USD - max(estimated, billed_usd):.4f}",
    ]
    return "\n".join(lines)


def approve_run(key: str) -> LedgerEntry:
    """Estimate a planned run, refuse it if over budget, otherwise record it in the ledger."""
    run = planned_run(key)
    rates = load_rates()
    estimate = run.estimate(rates)
    check_budget(estimate, ledger_total(read_ledger()))
    entry = LedgerEntry(
        at=datetime.now(UTC).isoformat(timespec="seconds"),
        stage=run.stage,
        run=run.key,
        estimate_usd=round(estimate, 4),
        rates_fetched_on=rates.fetched_on,
    )
    append_entry(entry)
    return entry


def approved_message(entry: LedgerEntry) -> str:
    return f"approved {entry.run}: estimate ${entry.estimate_usd:.4f}, logged to the ledger"


def run_probe(
    rounds: list[int],
    max_tokens: int,
    results_dir: Path = PROBES_DIR,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Budget-check, wait for the Server, then send each round's requests at once.

    The budget check runs here, after the arguments are parsed, so a mistyped N records
    nothing in the ledger. Every request is saved, failures included.
    """
    print(approved_message(approve_run("boot")))
    url, headers = client.server_url(), auth_headers()
    with httpx.Client(headers=headers, timeout=120) as http:
        ready = client.wait_until_ready(http, url, deadline_s=pins.STARTUP_TIMEOUT_S + 120)
    print(f"ready after {ready.seconds:.1f} s ({ready.polls} health checks)")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / run_id / "requests.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with path.open("w") as out:
        for number, concurrency in enumerate(rounds, start=1):
            prefix = f"{run_id}-r{number}-n{concurrency}"
            records = asyncio.run(
                client.probe_round(url, headers, prefix, concurrency, max_tokens, transport)
            )
            out.writelines(
                json.dumps({"concurrency": concurrency, **record}) + "\n" for record in records
            )
            stats = latency.summary(records, max_tokens)
            failed += stats["failed"]
            print(latency.format_summary(concurrency, stats, max_tokens))
    print(f"saved {path}")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "pins":
        report = pins_report()
        print(json.dumps(report, indent=2))
        return 0 if report["modal_installed"] == report["modal_pinned"] else 1
    if arguments.command == "ps":
        active = apps.list_active()
        for row in active:
            print(f"{row.app_id}  {row.name}  {row.state}  tasks={row.tasks}")
        print(f"{len(active)} active project app(s)")
        return 0
    if arguments.command == "stop":
        remaining = apps.stop_all()
        if remaining:
            names = ", ".join(row.name for row in remaining)
            print(f"still active after stop: {names}")
            return 1
        print("0 active project apps")
        return 0
    if arguments.command == "rates":
        snapshot = refresh_rates()
        print(f"wrote configs/rates.json ({len(snapshot) - 1} prices, {snapshot['fetched_on']})")
        return 0
    if arguments.command == "cost":
        print(cost_report(load_rates()))
        return 0
    if arguments.command == "spend":
        print(spend_report(read_ledger(), float(fetch_billed())))
        return 0
    if arguments.command == "approve":
        print(approved_message(approve_run(arguments.run)))
        return 0
    if arguments.command == "manifest":
        files = fetch_manifest()
        write_manifest(files)
        print(f"wrote configs/model_manifest.json ({len(files)} files)")
        return 0
    if arguments.command == "ask":
        url = client.server_url()
        with httpx.Client(headers=auth_headers(), timeout=120) as http:
            first_check = datetime.now(UTC).isoformat(timespec="milliseconds")
            ready = client.wait_until_ready(http, url, deadline_s=pins.STARTUP_TIMEOUT_S + 120)
            print(
                f"ready after {ready.seconds:.1f} s "
                f"({ready.polls} health checks, first at {first_check})"
            )
            started = time.monotonic()
            answer = client.ask(http, url, arguments.prompt)
        print(f"answered in {time.monotonic() - started:.2f} s, usage {answer['usage']}")
        print(answer["text"].strip())
        return 0
    if arguments.command == "proxy-token":
        token_id, environment, created = ensure_token()
        state = "created and stored in .env (secret hidden)" if created else "already in .env"
        print(f"proxy token {pins.PROJECT_TAG!r} ({token_id}): {state}; allowed in {environment!r}")
        return 0
    if arguments.command == "runs":
        copied = runs.download(modal.Volume.from_name(pins.RUNS_VOLUME))
        print(
            f"copied {len(copied)} file(s) from Volume {pins.RUNS_VOLUME!r} to {runs.RESULTS_DIR}/"
        )
        for record in runs.startup_records():
            print()
            print(format_record(record))
            metrics = runs.RESULTS_DIR / record["task_id"] / "metrics.jsonl"
            if metrics.exists():
                print(format_samples(load_samples(metrics.read_text())))
        return 0
    if arguments.command == "probe":
        return run_probe(arguments.n, arguments.max_tokens)
    if arguments.command == "smoke":
        return smoke.run_smoke()
    raise AssertionError(f"unhandled command: {arguments.command}")


if __name__ == "__main__":
    raise SystemExit(main())
