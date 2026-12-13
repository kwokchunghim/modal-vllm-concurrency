"""Stage 2's acceptance test: the whole instrument, end to end, in one command.

`make smoke` runs the budget check and deploys, then `run_smoke()`:
  1. confirms the Server has 0 containers, so the next request starts one from zero;
  2. waits for it to be ready, timing the cold start, then sends one streaming request;
  3. sends WARM_N streaming requests at once;
  4. waits for the container to scale down, so its records get their final commit;
  5. reads Modal's own statistics for the Server;
  6. collects the container's records from the runs Volume;
  7. checks everything and writes results/stage-2/<run-id>/summary.md.
Then make stops the app, whatever the result. The checks are pure functions.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import modal

from modal_vllm_concurrency import apps, client, latency, pins, runs
from modal_vllm_concurrency.counters import SERIES, format_samples, gaps, load_samples
from modal_vllm_concurrency.phases import iso
from modal_vllm_concurrency.proxy_token import auth_headers

RESULTS_DIR = Path("results/stage-2")
WARM_N = 4
ROUNDS = (("cold", 1), ("warm", WARM_N))  # (name, requests at once)
MAX_TOKENS = 128
# Thresholds from the Stage 2 plan (PR 6's done-when list).
TTFT_P95_LIMIT_S = 1.0
ITL_P50_RANGE_S = (0.020, 0.050)
GAP_LIMIT_S = 2.0
SCALE_DOWN_TIMEOUT_S = pins.SCALEDOWN_WINDOW_S + 180


@dataclasses.dataclass(frozen=True)
class Check:
    name: str
    problems: list[str]

    @property
    def passed(self) -> bool:
        return not self.problems


# --- Checks: each returns the problems it found; an empty list is a pass. ---


def check_cold_start(tasks_before: int | None) -> list[str]:
    if tasks_before is None:
        return [f"{pins.SERVER_APP} is not deployed"]
    if tasks_before:
        return [f"{tasks_before} container(s) already running, so the start was not from zero"]
    return []


def check_one_container(records: list[dict[str, Any]]) -> list[str]:
    if len(records) == 1:
        return []
    return [f"expected 1 new container record, found {len(records)}"]


def check_start_up(record: dict[str, Any]) -> list[str]:
    problems = []
    if record["total_s"] is None:
        problems.append("vLLM never reported ready")
    if record["missing"]:
        problems.append(f"phases missing: {', '.join(record['missing'])}")
    if not record["kv_cache_tokens"]:
        problems.append("KV cache size not reported")
    return problems


def check_requests(records: list[dict[str, Any]], sent: int, max_tokens: int) -> list[str]:
    problems = [f"sent {sent} requests but recorded {len(records)}"] if len(records) != sent else []
    for record in records:
        if not latency.completed(record, max_tokens):
            tokens = (record["usage"] or {}).get("completion_tokens")
            problems.append(
                f"{record['request_id']}: status {record['status']}, {tokens} of {max_tokens} "
                f"tokens, error {record['error']}"
            )
    return problems


def check_latency(stats: dict[str, Any]) -> list[str]:
    problems = []
    ttft_p95, itl_p50 = stats["ttft_p95_s"], stats["itl_p50_s"]
    if ttft_p95 is None:
        problems.append("warm TTFT p95 not measured")
    elif ttft_p95 > TTFT_P95_LIMIT_S:
        problems.append(f"warm TTFT p95 {ttft_p95} s is over {TTFT_P95_LIMIT_S} s")
    low, high = ITL_P50_RANGE_S
    if itl_p50 is None:
        problems.append("warm ITL p50 not measured")
    elif not low <= itl_p50 <= high:
        problems.append(f"warm ITL p50 {itl_p50} s is outside {low}-{high} s")
    return problems


def check_counters(samples: list[dict[str, Any]], requests: list[dict[str, Any]]) -> list[str]:
    """Present, gap-free, saw the warm requests together, and ended with the client's totals.

    The totals catch a sampler that stopped early, which leaves no gap to find.
    """
    if not samples:
        return ["no counter samples"]
    problems = [
        f"gap of {seconds} s after {start}" for start, seconds in gaps(samples, GAP_LIMIT_S)
    ]
    missing = [key for key in SERIES if all(row[key] is None for row in samples)]
    if missing:
        problems.append(f"series missing: {', '.join(missing)}")
    peak = max((row["running"] or 0) for row in samples)
    if peak < WARM_N:
        problems.append(f"peak running {peak:g}, expected {WARM_N}")
    last = samples[-1]
    for counter, usage_key in (
        ("prompt_tokens_total", "prompt_tokens"),
        ("generation_tokens_total", "completion_tokens"),
    ):
        client_total = sum((record["usage"] or {}).get(usage_key, 0) for record in requests)
        if last[counter] != client_total:
            problems.append(f"{counter} ended at {last[counter]}, client counted {client_total}")
    return problems


def check_scaled_down(tasks_after: int | None) -> list[str]:
    if tasks_after is None:
        return ["never saw the container count: the app was not listed, or every listing failed"]
    if tasks_after:
        return [f"{tasks_after} container(s) still running after {SCALE_DOWN_TIMEOUT_S} s"]
    return []


# --- Summary ---


def _ms(value: float | None) -> str:
    return "?" if value is None else f"{value * 1000:.0f}"


def _show(value: float | None, spec: str) -> str:
    """A value the container may not have reported: "?" when it is missing."""
    return "?" if value is None else format(value, spec)


def _cell(text: str) -> str:
    """Text that stays in one Markdown table cell: one line, with its pipes escaped."""
    return " ".join(text.split()).replace("|", "\\|")


def _modal_lines(modal_view: dict[str, Any]) -> list[str]:
    """Modal's `Server.stats()` in a few lines, whatever metrics it names."""
    if "error" in modal_view:
        return [f"- Could not read Modal's stats: {' '.join(str(modal_view['error']).split())}"]

    def distribution(label: str, stats: dict[str, Any]) -> str:
        values = ", ".join(f"p{p['percentile']:g} {p['value']:.4g}" for p in stats["percentiles"])
        return f"- {label}: {values} {stats['unit']}"

    by_status = modal_view.get("request_count_by_status_code") or {}
    statuses = ", ".join(f"{code} × {count}" for code, count in sorted(by_status.items()))
    lines = [
        f"- Requests: {modal_view.get('request_count', '?')} (by status: {statuses or 'none'})",
        f"- Containers: {modal_view.get('container_started_count', '?')} started, "
        f"{modal_view.get('container_error_count', '?')} with errors",
    ]
    for group in ("request_percentile_stats", "container_percentile_stats"):
        lines += [distribution(label, stats) for label, stats in modal_view.get(group, {}).items()]
    inference = modal_view.get("inference")
    if inference:
        engine = f"{inference['engine']} ({inference['status']})"
        percentiles = inference.get("percentile_stats", {})
        lines += [distribution(f"{engine} {label}", stats) for label, stats in percentiles.items()]
        scalars = inference.get("scalar_stats", {})
        if scalars:
            lines.append(f"- {engine} " + ", ".join(f"{k} {v:.4g}" for k, v in scalars.items()))
        if not percentiles and not scalars:
            lines.append(f"- {engine}: no statistics")
    return lines


def render_summary(
    run_id: str,
    checks: list[Check],
    ready_s: float,
    startup: dict[str, Any] | None,
    rounds: dict[str, dict[str, Any]],
    samples: list[dict[str, Any]],
    modal_view: dict[str, Any],
) -> str:
    passed = sum(check.passed for check in checks)
    try:
        modal_lines = _modal_lines(modal_view)
    except (
        Exception
    ) as error:  # Modal's view is context only; a new shape must not lose the summary
        modal_lines = [
            f"- Could not summarise Modal's stats ({type(error).__name__}); see `modal_stats.json`."
        ]
    lines = [
        f"# Stage 2 smoke test {run_id}",
        "",
        f"**{'PASS' if passed == len(checks) else 'FAIL'}**: {passed} of {len(checks)} checks.",
        "",
        "| Check | Result | Problems |",
        "|---|---|---|",
        *(
            f"| {check.name} | {'pass' if check.passed else '**FAIL**'} | "
            f"{_cell('; '.join(check.problems)) or '-'} |"
            for check in checks
        ),
        "",
        "## Start from zero",
        "",
        f"Client: first health check to ready, **{ready_s:.1f} s**.",
        "",
    ]
    if startup:
        lines += [
            f"Container `{startup['task_id']}`, started {startup['started_at']}:",
            "",
            "| Phase | Seconds |",
            "|---|---|",
            *(f"| {row['name']} | {_show(row['seconds'], '.1f')} |" for row in startup["phases"]),
            f"| **container total** | **{_show(startup['total_s'], '.1f')}** |",
            "",
            f"KV cache capacity: **{_show(startup['kv_cache_tokens'], ',')} tokens**.",
            "",
        ]
    lines += [
        f"## Requests ({MAX_TOKENS} output tokens each)",
        "",
        "| Round | Sent | Completed | Failed | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) |",
        "|---|---|---|---|---|---|",
        *(
            f"| {name} | {s['sent']} | {s['completed']} | {s['failed']} | "
            f"{_ms(s['ttft_p50_s'])} / {_ms(s['ttft_p95_s'])} | "
            f"{_ms(s['itl_p50_s'])} / {_ms(s['itl_p95_s'])} |"
            for name, s in rounds.items()
        ),
        "",
        "## Container counters",
        "",
    ]
    if samples:
        last = samples[-1]
        counters = format_samples(samples).strip().removeprefix("counters: ")
        lines += [
            counters[0].upper() + counters[1:] + ".",
            f"Totals at the end: {_show(last['prompt_tokens_total'], 'g')} prompt tokens, "
            f"{_show(last['generation_tokens_total'], 'g')} generated.",
            "",
        ]
    lines += [
        "## Modal's view",
        "",
        "From `Server.stats()` over the run; recorded, not checked. All of it: `modal_stats.json`.",
        "",
        *modal_lines,
        "",
    ]
    return "\n".join(lines)


# --- Orchestration (talks to Modal) ---


def server_tasks() -> int | None:
    """Containers the deployed Server is running now; None if it is not deployed."""
    rows = [row for row in apps.list_active() if row.name == pins.SERVER_APP]
    return sum(row.tasks for row in rows) if rows else None


def wait_for_scale_down(
    timeout_s: float = SCALE_DOWN_TIMEOUT_S,
    poll_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int | None:
    """Poll until the Server has 0 containers or time is up; return the last count seen.

    None means no count was seen: the app was not listed, or every listing failed. A failed
    listing is retried at the next poll, so one network error does not end a paid run.
    """
    deadline = clock() + timeout_s
    tasks: int | None = None
    while True:
        try:
            tasks = server_tasks()
            if not tasks:  # 0 containers, or the app is not listed
                return tasks
        except subprocess.SubprocessError as error:
            print(f"listing apps failed, retrying: {error}")
        if clock() >= deadline:
            return tasks
        sleep(poll_s)


def modal_stats(since: float) -> dict[str, Any]:
    """Modal's own view of the Server since the run began; an error is recorded, not raised."""
    try:
        server = modal.Server.from_name(pins.SERVER_APP, pins.SERVER_CLASS)
        stats = server.stats(since=datetime.fromtimestamp(since, UTC))
        return dataclasses.asdict(stats)
    except Exception as error:  # Modal's view is context only; it must not fail the run
        return {"error": f"{type(error).__name__}: {error}"}


def runs_volume() -> runs.ReadableVolume:
    return modal.Volume.from_name(pins.RUNS_VOLUME)


def run_smoke(
    results_dir: Path = RESULTS_DIR, transport: httpx.AsyncBaseTransport | None = None
) -> int:
    started = time.time()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tasks_before = server_tasks()
    print(f"smoke {run_id}: {tasks_before} container(s) before the first request")
    cold_start = check_cold_start(tasks_before)
    if cold_start:  # the run cannot pass, so send nothing
        print(f"not starting: {'; '.join(cold_start)}")
        return 1
    out = results_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    url, headers = client.server_url(), auth_headers()
    with httpx.Client(headers=headers, timeout=120) as http:
        ready = client.wait_until_ready(http, url, deadline_s=pins.STARTUP_TIMEOUT_S + 120)
    print(f"ready after {ready.seconds:.1f} s ({ready.polls} health checks)")

    rounds: dict[str, list[dict[str, Any]]] = {}
    for name, concurrency in ROUNDS:
        prefix = f"{run_id}-{name}-n{concurrency}"
        rounds[name] = asyncio.run(
            client.probe_round(url, headers, prefix, concurrency, MAX_TOKENS, transport)
        )
        stats = latency.summary(rounds[name], MAX_TOKENS)
        print(latency.format_summary(concurrency, stats, MAX_TOKENS))
    requests = [record for records in rounds.values() for record in records]
    with (out / "requests.jsonl").open("w") as stream:
        for name, records in rounds.items():
            stream.writelines(json.dumps({"round": name, **record}) + "\n" for record in records)

    print(f"waiting for scale-down (up to {SCALE_DOWN_TIMEOUT_S} s)")
    tasks_after = wait_for_scale_down()
    modal_view = modal_stats(started)
    (out / "modal_stats.json").write_text(json.dumps(modal_view, indent=2, default=str) + "\n")

    runs.download(runs_volume(), runs.RESULTS_DIR)
    new = [
        record
        for record in runs.startup_records(runs.RESULTS_DIR)
        if record["started_at"] >= iso(started)
    ]
    startup = new[0] if len(new) == 1 else None
    samples: list[dict[str, Any]] = []
    if startup:
        folder = runs.RESULTS_DIR / startup["task_id"]
        for name in ("startup.json", "metrics.jsonl"):
            if (folder / name).exists():
                shutil.copy(folder / name, out / name)
        if (folder / "metrics.jsonl").exists():
            samples = load_samples((folder / "metrics.jsonl").read_text())

    warm = latency.summary(rounds["warm"], MAX_TOKENS)
    skipped = [f"skipped: found {len(new)} new container records, expected 1"]
    checks = [
        Check("Started from zero", cold_start),
        Check("One new container recorded", check_one_container(new)),
        Check("Start-up phases and KV capacity", check_start_up(startup) if startup else skipped),
        Check("Every request completed", check_requests(requests, 1 + WARM_N, MAX_TOKENS)),
        Check("Warm TTFT and ITL in range", check_latency(warm)),
        Check(
            "Counters complete and gap-free",
            check_counters(samples, requests) if startup else skipped,
        ),
        Check("Scaled back to 0", check_scaled_down(tasks_after)),
    ]
    summary = render_summary(
        run_id,
        checks,
        ready.seconds,
        startup,
        {
            f"{name}, N={concurrency}": latency.summary(rounds[name], MAX_TOKENS)
            for name, concurrency in ROUNDS
        },
        samples,
        modal_view,
    )
    (out / "summary.md").write_text(summary)
    for check in checks:
        print(f"  {'pass' if check.passed else 'FAIL'}  {check.name}  {'; '.join(check.problems)}")
    print(f"wrote {out / 'summary.md'}")
    return 0 if all(check.passed for check in checks) else 1
