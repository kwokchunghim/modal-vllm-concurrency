from __future__ import annotations

import http.client
import io
import json
import urllib.error
from pathlib import Path
from typing import Any

from modal_vllm_concurrency.counters import (
    format_samples,
    gaps,
    load_samples,
    read_counters,
    sample,
)
from modal_vllm_concurrency.phases import iso

# The Server's real /metrics page after one request (Stage 2 PR 3): 11 prompt tokens,
# 64 generated, nothing running.
SNAPSHOT = (Path(__file__).parent / "fixtures" / "vllm_metrics_after_one_request.txt").read_text()


def test_reads_each_series_from_the_real_page() -> None:
    assert read_counters(SNAPSHOT) == {
        "kv_cache_usage": 0.0,
        "running": 0.0,
        "waiting": 0.0,
        "waiting_for_capacity": 0.0,
        "preemptions_total": 0.0,  # not vllm:num_preemptions_created (1.797e9)
        "prompt_tokens_total": 11.0,
        "generation_tokens_total": 64.0,
    }


def test_reads_live_values_among_the_rest_of_the_page() -> None:
    page = SNAPSHOT.replace(
        'vllm:num_requests_running{engine="0",model_name="qwen3-8b"} 0.0',
        'vllm:num_requests_running{engine="0",model_name="qwen3-8b"} 3.0',
    ).replace(
        'vllm:kv_cache_usage_perc{engine="0",model_name="qwen3-8b"} 0.0',
        'vllm:kv_cache_usage_perc{engine="0",model_name="qwen3-8b"} 0.25',
    )

    counters = read_counters(page)

    assert counters["running"] == 3.0
    assert counters["kv_cache_usage"] == 0.25


def test_labels_in_any_order_or_absent_and_the_capacity_reason_only() -> None:
    page = "\n".join(
        [
            "# HELP vllm:num_requests_running Number of requests in model execution batches.",
            "vllm:num_requests_running 2",
            'vllm:kv_cache_usage_perc{model_name="other"} 4.2e-01',
            'vllm:num_requests_waiting_by_reason{engine="0",reason="deferred"} 7.0',
            'vllm:num_requests_waiting_by_reason{reason="capacity",engine="0"} 5.0',
        ]
    )

    counters = read_counters(page)

    assert counters["running"] == 2.0
    assert counters["kv_cache_usage"] == 0.42
    assert counters["waiting_for_capacity"] == 5.0


def test_a_series_missing_from_the_page_is_none_not_zero() -> None:
    counters = read_counters('vllm:num_requests_running{engine="0"} 1.0\n')

    assert counters["running"] == 1.0
    assert [key for key, value in counters.items() if value is None] == [
        "kv_cache_usage",
        "waiting",
        "waiting_for_capacity",
        "preemptions_total",
        "prompt_tokens_total",
        "generation_tokens_total",
    ]


def test_sample_writes_a_line_a_second_and_skips_seconds_vllm_does_not_answer() -> None:
    now = [100.0]
    waits: list[float] = []
    answers: list[Exception | None] = [None, None, urllib.error.URLError("refused"), None]

    def fetch() -> str:
        error = answers.pop(0)
        if error:
            raise error
        now[0] += 0.1  # reading the page takes 0.1 s
        return SNAPSHOT

    def wait(seconds: float) -> bool:
        waits.append(round(seconds, 3))
        now[0] += seconds
        return not answers  # stop once every answer is used

    out = io.StringIO()
    sample(fetch, out, lambda: now[0], wait)

    rows = load_samples(out.getvalue())
    # Stamped when the read starts, so a slow read under load does not shift the time.
    assert [row["at"] for row in rows] == [iso(100.0), iso(101.0), iso(103.0)]
    assert rows[0]["prompt_tokens_total"] == 11.0
    assert waits == [0.9, 0.9, 1.0, 0.9]  # keeps to whole seconds despite the read time


def test_sample_carries_on_after_reads_that_fail_in_any_way() -> None:
    now = [0.0]
    answers: list[str | Exception] = [
        SNAPSHOT,
        http.client.IncompleteRead(b"vllm:num_req"),  # page cut off: not an OSError
        http.client.BadStatusLine("garbled"),  # not an OSError either
        'vllm:num_requests_running{engine="0"} not-a-number\n',
        SNAPSHOT,
    ]

    def fetch() -> str:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def wait(seconds: float) -> bool:
        now[0] += seconds
        return not answers

    out = io.StringIO()
    sample(fetch, out, lambda: now[0], wait)

    rows = load_samples(out.getvalue())
    assert [row["at"] for row in rows] == [iso(0.0), iso(4.0)]
    assert gaps(rows) == [(iso(0.0), 4.0)]  # the failures show up as a gap


def rows_at(*seconds: float) -> list[dict[str, Any]]:
    return [{"at": iso(t), "running": 1.0, "kv_cache_usage": 0.5} for t in seconds]


def test_gaps_flags_a_three_second_hole_only() -> None:
    assert gaps(rows_at(0, 1, 2, 5, 6, 8)) == [(iso(2), 3.0)]


def test_load_samples_skips_a_last_line_still_being_written() -> None:
    complete = json.dumps({"at": iso(0), "running": 1.0})
    assert load_samples(f'{complete}\n{{"at": "2026-12') == [{"at": iso(0), "running": 1.0}]
    assert load_samples("") == []


def test_format_samples_summarises_span_gap_peaks_and_missing_series() -> None:
    rows = [
        {"at": iso(0), "running": 0.0, "waiting": 0.0, "kv_cache_usage": 0.0},
        {"at": iso(1), "running": 1.0, "waiting": 0.0, "kv_cache_usage": 0.0068},
        {"at": iso(4), "running": 0.0, "waiting": 0.0, "kv_cache_usage": 0.0},
    ]
    for row in rows:
        row |= {
            "waiting_for_capacity": 0.0,
            "preemptions_total": 0.0,
            "prompt_tokens_total": None,
            "generation_tokens_total": 64.0,
        }

    assert format_samples(rows) == (
        "  counters: 3 samples over 4 s, longest gap 3.0 s; peak running 1, waiting 0, "
        "KV cache 0.7%; missing: prompt_tokens_total"
    )
    assert format_samples([]) == "  counters: no samples"
