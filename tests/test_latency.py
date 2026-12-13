from __future__ import annotations

from typing import Any

import pytest

from modal_vllm_concurrency.latency import (
    completed,
    format_summary,
    itls,
    percentile,
    summary,
    ttft,
)


def record(offsets: list[float], status: int | None = 200, tokens: int = 3) -> dict[str, Any]:
    usage = {"prompt_tokens": 20, "completion_tokens": tokens} if status == 200 else None
    return {"status": status, "token_offsets_s": offsets, "usage": usage}


def test_ttft_is_the_first_arrival_and_itl_the_gaps_after_it() -> None:
    sample = record([0.2, 0.23, 0.27])

    assert ttft(sample) == 0.2
    assert itls(sample) == pytest.approx([0.03, 0.04])
    assert ttft(record([], status=429)) is None
    assert itls(record([], status=429)) == []


def test_percentile_interpolates_between_ranks() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.95) == pytest.approx(3.85)
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([], 0.5) is None


def test_completed_needs_status_200_and_exactly_max_tokens() -> None:
    assert completed(record([0.1, 0.2, 0.3]), max_tokens=3)
    assert not completed(record([0.1, 0.2], tokens=2), max_tokens=3)
    assert not completed(record([], status=503), max_tokens=3)
    assert not completed(record([0.1, 0.2, 0.3]) | {"error": "stream ended without [DONE]"}, 3)


def test_summary_counts_failures_and_pools_gaps_across_requests() -> None:
    records = [
        record([0.2, 0.23, 0.27]),
        record([0.4, 0.45, 0.47]),
        record([], status=429),
    ]

    stats = summary(records, max_tokens=3)

    assert (stats["sent"], stats["completed"], stats["failed"]) == (3, 2, 1)
    assert stats["prompt_tokens"] == 40
    assert stats["ttft_p50_s"] == pytest.approx(0.3)
    assert stats["itl_p50_s"] == pytest.approx(0.035)  # gaps 0.03, 0.04, 0.05, 0.02


def test_format_summary() -> None:
    stats = {
        "sent": 4,
        "completed": 4,
        "failed": 0,
        "prompt_tokens": 80,
        "ttft_p50_s": 0.2104,
        "ttft_p95_s": 0.25,
        "itl_p50_s": 0.0337,
        "itl_p95_s": None,
    }

    assert format_summary(4, stats, 128) == (
        "N=4   sent 4, completed 4 (128 tokens each), failed 0; prompt tokens 80\n"
        "       TTFT p50 210.4 ms  p95 250.0 ms   ITL p50 33.7 ms  p95 ? ms"
    )
