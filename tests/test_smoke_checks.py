from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from modal.types import FileEntry, FileEntryType

from modal_vllm_concurrency import apps, pins, runs, smoke
from modal_vllm_concurrency import client as client_module
from modal_vllm_concurrency.apps import AppRow
from modal_vllm_concurrency.client import Ready
from modal_vllm_concurrency.counters import gaps as gaps_in
from modal_vllm_concurrency.counters import load_samples
from modal_vllm_concurrency.latency import summary as latency_summary
from modal_vllm_concurrency.smoke import (
    Check,
    check_cold_start,
    check_counters,
    check_latency,
    check_one_container,
    check_requests,
    check_scaled_down,
    check_start_up,
    render_summary,
)

# The PR 6 run: one container's start-up and counters, and the 21 requests it served
# (rounds of 1, 4 and 16, 128 tokens each). Its counters ended at the client's totals.
RUN = Path(__file__).parent / "fixtures" / "pr6_run"
STARTUP: dict[str, Any] = json.loads((RUN / "startup.json").read_text())
SAMPLES = load_samples((RUN / "metrics.jsonl").read_text())
REQUESTS = [json.loads(line) for line in (RUN / "requests.jsonl").read_text().splitlines()]
WARM = [record for record in REQUESTS if record["concurrency"] == 4]


def test_cold_start_needs_zero_containers_before_the_first_request() -> None:
    assert check_cold_start(0) == []
    assert check_cold_start(1) == ["1 container(s) already running, so the start was not from zero"]
    assert check_cold_start(None) == ["vllm-bench-server is not deployed"]


def test_exactly_one_new_container() -> None:
    assert check_one_container([STARTUP]) == []
    assert check_one_container([]) == ["expected 1 new container record, found 0"]


def test_start_up_passes_on_the_real_record_and_names_what_is_missing() -> None:
    assert check_start_up(STARTUP) == []
    assert check_start_up(STARTUP | {"missing": ["flashinfer_jit"]}) == [
        "phases missing: flashinfer_jit"
    ]
    assert check_start_up(STARTUP | {"total_s": None, "kv_cache_tokens": None}) == [
        "vLLM never reported ready",
        "KV cache size not reported",
    ]


def test_requests_pass_when_all_finish_and_name_the_one_that_did_not() -> None:
    assert check_requests(REQUESTS, sent=21, max_tokens=128) == []

    broken = REQUESTS[0] | {"usage": None, "error": "stream ended without [DONE]"}
    assert check_requests([broken, *REQUESTS[1:]], sent=21, max_tokens=128) == [
        f"{broken['request_id']}: status 200, None of 128 tokens, error stream ended without [DONE]"
    ]
    assert check_requests(REQUESTS[:20], sent=21, max_tokens=128) == [
        "sent 21 requests but recorded 20"
    ]


def test_latency_passes_on_the_real_warm_round_and_fails_outside_the_limits() -> None:
    assert check_latency(latency_summary(WARM, 128)) == []
    assert check_latency({"ttft_p95_s": 1.4, "itl_p50_s": 0.08}) == [
        "warm TTFT p95 1.4 s is over 1.0 s",
        "warm ITL p50 0.08 s is outside 0.02-0.05 s",
    ]
    assert check_latency({"ttft_p95_s": None, "itl_p50_s": None}) == [
        "warm TTFT p95 not measured",
        "warm ITL p50 not measured",
    ]


def test_counters_pass_on_the_real_run() -> None:
    assert check_counters(SAMPLES, REQUESTS) == []


def test_counters_report_a_gap() -> None:
    holed = SAMPLES[:10] + SAMPLES[13:]

    assert check_counters(holed, REQUESTS) == [f"gap of 4.001 s after {SAMPLES[9]['at']}"]


def test_counters_catch_a_sampler_that_stopped_early_although_there_is_no_gap() -> None:
    stopped = SAMPLES[:15]  # ends 2 s into the N=16 round: every prompt read, output not done

    assert gaps_in(stopped) == []
    assert check_counters(stopped, REQUESTS) == [
        "generation_tokens_total ended at 1289.0, client counted 2688"
    ]


def test_counters_need_the_warm_requests_running_together_and_every_series() -> None:
    quiet = [row | {"running": min(row["running"], 1.0), "waiting": None} for row in SAMPLES]

    assert check_counters(quiet, REQUESTS) == [
        "series missing: waiting",
        "peak running 1, expected 4",
    ]
    assert check_counters([], REQUESTS) == ["no counter samples"]


def test_scaled_down() -> None:
    assert check_scaled_down(0) == []
    assert check_scaled_down(2) == ["2 container(s) still running after 240 s"]
    assert check_scaled_down(None) == [
        "never saw the container count: the app was not listed, or every listing failed"
    ]


@pytest.mark.parametrize(
    ("listings", "expected", "slept"),
    [
        pytest.param([1, 1, 0], 0, 10.0, id="drops-to-0"),
        pytest.param([None], None, 0.0, id="app-not-listed"),
        pytest.param(
            [subprocess.CalledProcessError(1, "modal"), 0], 0, 5.0, id="retries-a-failure"
        ),
        pytest.param([1, 1, 1, 1], 1, 15.0, id="time-up"),
        pytest.param([subprocess.CalledProcessError(1, "modal")] * 4, None, 15.0, id="all-fail"),
    ],
)
def test_wait_for_scale_down(
    monkeypatch: pytest.MonkeyPatch, listings: list[Any], expected: int | None, slept: float
) -> None:
    """Each listing is a container count, None for an app that is not listed, or an error."""

    def list_active() -> list[AppRow]:
        answer = listings.pop(0)
        if isinstance(answer, Exception):
            raise answer
        others = [AppRow("ap-2", "vllm-bench-weights", "deployed", 3)]
        mine = [] if answer is None else [AppRow("ap-1", pins.SERVER_APP, "deployed", answer)]
        return others + mine

    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(apps, "list_active", list_active)

    tasks = smoke.wait_for_scale_down(timeout_s=12, poll_s=5, clock=lambda: now[0], sleep=sleep)

    assert (tasks, now[0], listings) == (expected, slept, [])


def test_summary_shows_the_result_phases_kv_and_latency() -> None:
    checks = [Check("Started from zero", []), Check("Scaled back to 0", ["2 container(s) still"])]
    rounds = {"warm, N=4": latency_summary(WARM, 128)}

    text = render_summary("RUN", checks, 176.8, STARTUP, rounds, SAMPLES, {"request_count": 5})

    assert "**FAIL**: 1 of 2 checks." in text
    assert "| Scaled back to 0 | **FAIL** | 2 container(s) still |" in text
    assert "| flashinfer_jit | 75.9 |" in text
    assert "| **container total** | **170.0** |" in text
    assert "KV cache capacity: **18,944 tokens**." in text
    assert "| warm, N=4 | 4 | 4 | 0 | 531 / 656 | 36 / 38 |" in text
    assert "longest gap 1.0 s; peak running 16, waiting 0, KV cache 16.3%; missing: none." in text
    assert "Totals at the end: 709 prompt tokens, 2688 generated." in text
    assert "- Requests: 5" in text


def test_summary_lists_modals_numbers_in_a_few_lines_and_points_to_the_raw_file() -> None:
    """From the Stage 2 smoke run's real `Server.stats()`, saved as modal_stats.json."""
    modal_view = json.loads((Path(__file__).parent / "fixtures" / "modal_stats.json").read_text())

    text = render_summary("RUN", [], 1.0, None, {}, [], modal_view)

    section = text[text.index("## Modal's view") :]
    assert "```" not in section
    assert section.splitlines()[2:] == [
        "From `Server.stats()` over the run; recorded, not checked. All of it: `modal_stats.json`.",
        "",
        "- Requests: 160 (by status: 200 × 6, 500 × 154)",
        "- Containers: 1 started, 0 with errors",
        "- Request latency 5xx (s): p50 5.226e-05, p90 6.358e-05, p99 8.567e-05 seconds",
        "- Request latency 2xx (s): p50 4.776, p90 4.954, p99 4.955 seconds",
        "- Startup time (s): p50 171.1, p90 171.1, p99 171.1 seconds",
        "- GPU utilization (%): p50 0, p90 11.4, p99 100 percentage",
        "- CPU usage (cores): p50 1.027, p90 2.03, p99 3.048 cores",
        "- Memory usage (GiB): p50 3.089, p90 3.237, p99 4.181 GiB",
        "- vllm (available) time_to_first_token: p50 0.09, p90 0.2125, p99 0.2463 seconds",
        "- vllm (available) end_to_end_latency: p50 3.75, p90 4.75, p99 4.975 seconds",
        "- vllm (available) cached_input_tokens_per_second 0, output_tokens_per_second 0, "
        "input_tokens_per_second 0",
    ]


def test_summary_says_when_modals_numbers_are_missing() -> None:
    failed = render_summary("RUN", [], 1.0, None, {}, [], {"error": "NotFoundError: no app"})
    sparse = render_summary("RUN", [], 1.0, None, {}, [], {"request_count": 0, "inference": None})

    assert "- Could not read Modal's stats: NotFoundError: no app" in failed
    assert "- Requests: 0 (by status: none)" in sparse


def test_summary_puts_a_multi_line_error_on_one_line() -> None:
    text = render_summary(
        "RUN", [], 1.0, None, {}, [], {"error": "ConnectionError: lost\n# details"}
    )

    assert "- Could not read Modal's stats: ConnectionError: lost # details" in text
    assert "\n# details" not in text


def test_summary_shows_the_vllm_status_when_modal_has_no_vllm_figures() -> None:
    inference = {"engine": "vllm", "status": "no_data", "percentile_stats": {}, "scalar_stats": {}}

    text = render_summary(
        "RUN", [], 1.0, None, {}, [], {"request_count": 1, "inference": inference}
    )

    assert "- vllm (no_data): no statistics" in text


@pytest.mark.parametrize(
    ("stats", "error"),
    [
        pytest.param({"Startup time (s)": {"percentiles": []}}, "KeyError", id="renamed-field"),
        pytest.param(
            {"Startup time (s)": {"unit": "s", "percentiles": [{"percentile": 50, "value": None}]}},
            "TypeError",
            id="missing-value",
        ),
    ],
)
def test_summary_still_writes_when_modals_stats_change_shape(
    stats: dict[str, Any], error: str
) -> None:
    checks = [Check("Started from zero", [])]

    text = render_summary("RUN", checks, 1.0, None, {}, [], {"container_percentile_stats": stats})

    assert "**PASS**: 1 of 1 checks." in text
    assert f"- Could not summarise Modal's stats ({error}); see `modal_stats.json`." in text


def test_summary_shows_a_question_mark_for_values_the_container_did_not_report() -> None:
    startup = STARTUP | {"total_s": None, "kv_cache_tokens": None}
    samples = [*SAMPLES[:-1], SAMPLES[-1] | {"prompt_tokens_total": None}]

    text = render_summary("RUN", [], 1.0, startup, {}, samples, {})

    assert "| **container total** | **?** |" in text
    assert "KV cache capacity: **? tokens**." in text
    assert "Totals at the end: ? prompt tokens, 2688 generated." in text


def test_summary_keeps_each_check_on_one_table_row() -> None:
    checks = [Check("Every request completed", ["r1: error <html>\n<body>bad | gateway"])]

    text = render_summary("RUN", checks, 1.0, None, {}, [], {})

    assert "| Every request completed | **FAIL** | r1: error <html> <body>bad \\| gateway |" in text


# --- run_smoke end to end, offline ---


class FakeVolume:
    """The runs Volume holding one new container's records."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def listdir(self, path: str, *, recursive: bool = False) -> list[FileEntry]:
        return [
            FileEntry(name, FileEntryType.FILE, 0, len(data)) for name, data in self.files.items()
        ]

    def read_file(self, path: str) -> Iterator[bytes]:
        yield self.files[path].encode()


def _fake_server() -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        token = {"choices": [{"index": 0, "text": "x"}], "usage": None}
        usage = {"prompt_tokens": 30, "completion_tokens": 128}
        events = [token, token, {"choices": [], "usage": usage}]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    return httpx.MockTransport(handle)


def _offline_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tasks_after: int) -> FakeVolume:
    # 5 requests (1 cold + 4 warm) of 30 prompt and 128 generated tokens.
    samples = [
        {
            "at": f"2099-01-01T00:00:{second:02d}.000+00:00",
            "kv_cache_usage": 0.01,
            "running": 4.0 if second == 3 else 1.0,
            "waiting": 0.0,
            "waiting_for_capacity": 0.0,
            "preemptions_total": 0.0,
            "prompt_tokens_total": 150.0 if second == 5 else 30.0,
            "generation_tokens_total": 640.0 if second == 5 else 128.0,
        }
        for second in range(6)
    ]
    startup = STARTUP | {"task_id": "ta-new", "started_at": "2099-01-01T00:00:00.000+00:00"}
    volume = FakeVolume(
        {
            "ta-new/startup.json": json.dumps(startup),
            "ta-new/metrics.jsonl": "".join(json.dumps(row) + "\n" for row in samples),
        }
    )
    monkeypatch.setattr(runs, "RESULTS_DIR", tmp_path / "runs")
    monkeypatch.setattr(smoke, "runs_volume", lambda: volume)
    monkeypatch.setattr(smoke, "server_tasks", lambda: 0)
    monkeypatch.setattr(smoke, "wait_for_scale_down", lambda: tasks_after)
    monkeypatch.setattr(smoke, "modal_stats", lambda since: {"request_count": 5})
    monkeypatch.setattr(smoke, "auth_headers", lambda: {})
    monkeypatch.setattr(smoke, "ITL_P50_RANGE_S", (0.0, 1.0))  # the fake server has no delay
    monkeypatch.setattr(client_module, "server_url", lambda: "https://example.modal.run")
    monkeypatch.setattr(client_module, "wait_until_ready", lambda *a, **k: Ready(170.0, 160))
    return volume


def test_run_smoke_passes_and_writes_every_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _offline_smoke(monkeypatch, tmp_path, tasks_after=0)

    status = smoke.run_smoke(results_dir=tmp_path / "stage-2", transport=_fake_server())

    out = next((tmp_path / "stage-2").iterdir())
    assert status == 0
    assert sorted(path.name for path in out.iterdir()) == [
        "metrics.jsonl",
        "modal_stats.json",
        "requests.jsonl",
        "startup.json",
        "summary.md",
    ]
    rows = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    assert [row["round"] for row in rows] == ["cold", "warm", "warm", "warm", "warm"]
    assert "**PASS**: 7 of 7 checks." in (out / "summary.md").read_text()


def test_run_smoke_fails_loudly_when_containers_stay_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _offline_smoke(monkeypatch, tmp_path, tasks_after=2)

    status = smoke.run_smoke(results_dir=tmp_path / "stage-2", transport=_fake_server())

    summary = next((tmp_path / "stage-2").glob("*/summary.md")).read_text()
    assert status == 1
    assert "**FAIL**: 6 of 7 checks." in summary
    assert (
        "FAIL  Scaled back to 0  2 container(s) still running after 240 s"
        in capsys.readouterr().out
    )


def test_run_smoke_sends_nothing_when_a_container_is_already_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _offline_smoke(monkeypatch, tmp_path, tasks_after=0)
    monkeypatch.setattr(smoke, "server_tasks", lambda: 1)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    status = smoke.run_smoke(
        results_dir=tmp_path / "stage-2", transport=httpx.MockTransport(handle)
    )

    assert (status, sent) == (1, [])
    assert not (tmp_path / "stage-2").exists()
    assert "1 container(s) already running" in capsys.readouterr().out


def test_run_smoke_says_why_it_skipped_checks_when_two_containers_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    volume = _offline_smoke(monkeypatch, tmp_path, tasks_after=0)
    second = json.loads(volume.files["ta-new/startup.json"]) | {"task_id": "ta-two"}
    volume.files["ta-two/startup.json"] = json.dumps(second)

    status = smoke.run_smoke(results_dir=tmp_path / "stage-2", transport=_fake_server())

    summary = next((tmp_path / "stage-2").glob("*/summary.md")).read_text()
    assert status == 1
    assert (
        "| One new container recorded | **FAIL** | expected 1 new container record, found 2 |"
        in summary
    )
    skipped = "**FAIL** | skipped: found 2 new container records, expected 1 |"
    assert f"| Start-up phases and KV capacity | {skipped}" in summary
    assert f"| Counters complete and gap-free | {skipped}" in summary
