"""vLLM's counters, read from its /metrics page once a second inside each container.

Polling the public URL reaches whichever container Modal picks, so each container samples
its own vLLM on localhost and appends one JSON line per second to its metrics.jsonl.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import IO, Any, Final

from modal_vllm_concurrency.phases import iso

# Our name -> (vLLM's series, labels it must have). Other labels (engine, model_name) are
# ignored: there is one engine per container.
SERIES: Final[dict[str, tuple[str, dict[str, str]]]] = {
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", {}),  # 0-1, share of KV cache in use
    "running": ("vllm:num_requests_running", {}),
    "waiting": ("vllm:num_requests_waiting", {}),
    "waiting_for_capacity": ("vllm:num_requests_waiting_by_reason", {"reason": "capacity"}),
    "preemptions_total": ("vllm:num_preemptions_total", {}),
    "prompt_tokens_total": ("vllm:prompt_tokens_total", {}),
    "generation_tokens_total": ("vllm:generation_tokens_total", {}),
}

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def read_counters(text: str) -> dict[str, float | None]:
    """The chosen series from a Prometheus text page. A series not on the page is None."""
    values: dict[str, float | None] = dict.fromkeys(SERIES)
    for line in text.splitlines():
        match = _SAMPLE.match(line)
        if not match:
            continue  # comments and blank lines
        name, labels = match.group(1), dict(_LABEL.findall(match.group(2) or ""))
        for key, (series, required) in SERIES.items():
            if values[key] is None and name == series and required.items() <= labels.items():
                values[key] = float(match.group(3))
    return values


def sample(
    fetch: Callable[[], str],
    out: IO[str],
    clock: Callable[[], float],
    wait: Callable[[float], bool],
    period_s: float = 1.0,
) -> None:
    """Append one line of counters per period until `wait` reports a stop.

    A read that fails in any way (no answer, a page cut off, a value that is not a number)
    writes no line, so it shows up as a gap, and sampling carries on. Each line is stamped
    when its read started, so a slow read under load does not shift its time.
    """
    next_at = clock()
    while True:
        at = clock()
        try:
            counters: dict[str, float | None] | None = read_counters(fetch())
        except Exception:  # an unexpected error must not end the sampling for good
            counters = None
        if counters is not None:
            out.write(json.dumps({"at": iso(at), **counters}) + "\n")
            out.flush()
        next_at += period_s
        if wait(max(0.0, next_at - clock())):
            return


def load_samples(text: str) -> list[dict[str, Any]]:
    """Parse metrics.jsonl. A last line without its newline is still being written: skipped."""
    lines = text.split("\n")
    return [json.loads(line) for line in lines[:-1] if line]


def gaps(samples: list[dict[str, Any]], limit_s: float = 2.0) -> list[tuple[str, float]]:
    """(start, seconds) of every hole between consecutive samples longer than `limit_s`."""
    times = [datetime.fromisoformat(row["at"]) for row in samples]
    return [
        (samples[i]["at"], round((later - earlier).total_seconds(), 3))
        for i, (earlier, later) in enumerate(zip(times, times[1:], strict=False))
        if (later - earlier).total_seconds() > limit_s
    ]


def format_samples(samples: list[dict[str, Any]]) -> str:
    """One line: how many samples, over what span, the longest gap and the peaks."""
    if not samples:
        return "  counters: no samples"
    times = [datetime.fromisoformat(row["at"]) for row in samples]
    steps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)]

    def peak(key: str) -> float | None:
        known = [row[key] for row in samples if row[key] is not None]
        return max(known) if known else None

    def show(value: float | None, unit: str = "g") -> str:
        return "?" if value is None else format(value, unit)

    missing = [key for key in SERIES if peak(key) is None]
    return (
        f"  counters: {len(samples)} samples over {(times[-1] - times[0]).total_seconds():.0f} s, "
        f"longest gap {max(steps, default=0.0):.1f} s; peak running {show(peak('running'))}, "
        f"waiting {show(peak('waiting'))}, KV cache {show(peak('kv_cache_usage'), '.1%')}; "
        f"missing: {', '.join(missing) or 'none'}"
    )
