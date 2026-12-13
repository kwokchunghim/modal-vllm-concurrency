"""What a user sees, from the streaming client's records: TTFT, ITL and their percentiles.

TTFT (time to first token): from sending the request to the first chunk of output.
ITL (inter-token latency): the gaps between consecutive chunks of one request.
"""

from __future__ import annotations

from typing import Any


def ttft(record: dict[str, Any]) -> float | None:
    offsets = record["token_offsets_s"]
    return float(offsets[0]) if offsets else None


def itls(record: dict[str, Any]) -> list[float]:
    offsets = record["token_offsets_s"]
    return [later - earlier for earlier, later in zip(offsets, offsets[1:], strict=False)]


def percentile(values: list[float], share: float) -> float | None:
    """Linear interpolation between the closest ranks (numpy's default); None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * share
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def completed(record: dict[str, Any], max_tokens: int) -> bool:
    """Finished with status 200, no error and exactly the requested number of output tokens."""
    usage = record["usage"] or {}
    return bool(
        record["status"] == 200
        and record.get("error") is None
        and usage.get("completion_tokens") == max_tokens
    )


def summary(records: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
    firsts = [value for record in records if (value := ttft(record)) is not None]
    gaps = [gap for record in records for gap in itls(record)]
    done = sum(completed(record, max_tokens) for record in records)
    return {
        "sent": len(records),
        "completed": done,
        "failed": len(records) - done,
        "prompt_tokens": sum((record["usage"] or {}).get("prompt_tokens", 0) for record in records),
        "ttft_p50_s": percentile(firsts, 0.5),
        "ttft_p95_s": percentile(firsts, 0.95),
        "itl_p50_s": percentile(gaps, 0.5),
        "itl_p95_s": percentile(gaps, 0.95),
    }


def format_summary(concurrency: int, stats: dict[str, Any], max_tokens: int) -> str:
    def ms(value: float | None) -> str:
        return "?" if value is None else f"{value * 1000:.1f}"

    return (
        f"N={concurrency:<3} sent {stats['sent']}, completed {stats['completed']} "
        f"({max_tokens} tokens each), failed {stats['failed']}; "
        f"prompt tokens {stats['prompt_tokens']}\n"
        f"       TTFT p50 {ms(stats['ttft_p50_s'])} ms  p95 {ms(stats['ttft_p95_s'])} ms   "
        f"ITL p50 {ms(stats['itl_p50_s'])} ms  p95 {ms(stats['itl_p95_s'])} ms"
    )
