from __future__ import annotations

import io
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from modal_vllm_concurrency.phases import PHASES, StartupLog, follow, format_record

# The first boot's container log (Stage 2 PR 3), as `modal app logs --timestamps` printed it:
# Modal's timestamp, then the line vLLM wrote. Progress bars are left out.
FIXTURE = Path(__file__).parent / "fixtures" / "vllm_first_boot.txt"


def boot_lines() -> list[tuple[float, str]]:
    rows = []
    for line in FIXTURE.read_text().splitlines():
        stamp, text = line[:25], line[26:]
        rows.append((datetime.fromisoformat(stamp).timestamp(), text))
    return rows


def first_boot(lines: list[tuple[float, str]]) -> StartupLog:
    # The first line is Modal's "Ready for task", printed as the container's code starts.
    startup = StartupLog(started_at=lines[0][0])
    for at, text in lines[1:]:
        startup.feed(text, at)
    return startup


def test_first_boot_splits_into_every_phase_in_order() -> None:
    startup = first_boot(boot_lines())

    assert [(name, round(seconds)) for name, seconds, _ in startup.durations()] == [
        ("imports", 13),
        ("engine_start", 25),
        ("weights", 12),
        ("torch_compile", 21),
        ("profile_run", 2),
        ("flashinfer_jit", 76),
        ("cuda_graphs", 12),
        ("kv_cache", 6),
        ("http_server", 2),
    ]
    assert startup.ready
    assert startup.missing() == []
    assert startup.kv_cache_tokens == 18_944


def test_each_phase_ends_at_exactly_one_real_line_and_other_lines_are_ignored() -> None:
    ended_by = {}
    for _, text in boot_lines():
        startup = StartupLog(started_at=0.0)
        startup.feed(text, 1.0)
        assert len(startup.ended) <= 1
        for name in startup.ended:
            ended_by[name] = text

    assert list(ended_by) == [phase.name for phase in PHASES]
    assert "flashinfer.jit: Building JIT module sampling" in ended_by["profile_run"]
    assert "Application startup complete." in ended_by["http_server"]


def test_a_missing_phase_is_reported_and_its_time_goes_to_the_next_phase() -> None:
    lines = [row for row in boot_lines() if "flashinfer.jit" not in row[1]]
    startup = first_boot(lines)

    rows = {name: round(seconds) for name, seconds, _ in startup.durations()}
    assert rows["profile_run+flashinfer_jit"] == 78
    assert "profile_run" not in rows
    assert startup.missing() == ["profile_run"]
    assert round(sum(rows.values())) == 169


def test_record_of_the_first_boot() -> None:
    record = first_boot(boot_lines()).record("ta-01")

    assert record["task_id"] == "ta-01"
    assert record["started_at"] == "2026-12-13T12:08:08.000+00:00"
    assert record["ready_at"] == "2026-12-13T12:10:57.000+00:00"
    assert record["total_s"] == 169.0
    assert record["phases"][5] == {
        "name": "flashinfer_jit",
        "seconds": 76.0,
        "ended_at": "2026-12-13T12:10:37.000+00:00",
    }
    assert record["missing"] == []
    assert record["kv_cache_tokens"] == 18_944


def test_record_before_vllm_is_ready_has_no_total() -> None:
    lines = [row for row in boot_lines() if "Application startup complete." not in row[1]]
    startup = first_boot(lines)
    record = startup.record("ta-01")

    assert not startup.ready
    assert record["ready_at"] is None
    assert record["total_s"] is None
    assert record["missing"] == ["http_server"]
    assert len(record["phases"]) == 8


def feed_through_follow(on_ready_error: bool = False) -> tuple[bytes, list[float]]:
    lines = boot_lines()
    now = [0.0]

    def stream() -> Iterator[bytes]:
        for at, text in lines[1:]:
            now[0] = at
            yield (text + "\n").encode()

    ready_totals: list[float] = []

    def on_ready(startup: StartupLog) -> None:
        ready_totals.append(startup.record("ta-01")["total_s"])
        if on_ready_error:
            raise OSError("volume commit failed")

    out = io.BytesIO()
    follow(stream(), out, StartupLog(started_at=lines[0][0]), on_ready, lambda: now[0])
    return out.getvalue(), ready_totals


def test_follow_copies_every_line_and_saves_once_when_ready() -> None:
    copied, ready_totals = feed_through_follow()

    expected = "".join(text + "\n" for _, text in boot_lines()[1:])
    assert copied.decode() == expected
    assert ready_totals == [169.0]


def test_follow_keeps_copying_after_a_failed_save() -> None:
    copied, ready_totals = feed_through_follow(on_ready_error=True)

    assert copied.decode().endswith('"GET /health HTTP/1.1" 200 OK\n')
    assert ready_totals == [169.0]


def test_format_record_prints_a_phase_table() -> None:
    record = {
        "task_id": "ta-01",
        "started_at": "2026-12-13T12:08:08.000+00:00",
        "total_s": 80.0,
        "phases": [{"name": "imports", "seconds": 13.0}, {"name": "weights+rest", "seconds": 67.0}],
        "missing": ["engine_start"],
        "kv_cache_tokens": 18_944,
    }

    assert format_record(record) == (
        "ta-01  started 2026-12-13T12:08:08.000+00:00  ready after 80.0 s  "
        "KV cache 18,944 tokens\n"
        "  imports             13.0 s\n"
        "  weights+rest        67.0 s\n"
        "  missing: engine_start"
    )
