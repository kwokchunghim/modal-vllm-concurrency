from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from modal_vllm_concurrency.client import Ready, ask, prompt_for, stream_one, wait_until_ready

URL = "https://example.modal.run"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _client(answers: list[int | Exception], seen: list[httpx.Request]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer)

    return httpx.Client(transport=httpx.MockTransport(handle), headers={"Modal-Key": "wk-abc"})


def test_waits_through_start_up_answers_until_health_is_200() -> None:
    seen: list[httpx.Request] = []
    answers: list[int | Exception] = [503, 503, httpx.ConnectError("reset"), 502, 200]
    clock = FakeClock()

    ready = wait_until_ready(
        _client(answers, seen), URL, deadline_s=60, clock=clock, sleep=clock.sleep
    )

    assert ready == Ready(seconds=4.0, polls=5)
    assert {str(r.url) for r in seen} == {f"{URL}/health"}
    assert all(r.headers["Modal-Key"] == "wk-abc" for r in seen)


def test_auth_failure_stops_at_once_instead_of_waiting() -> None:
    seen: list[httpx.Request] = []
    clock = FakeClock()

    with pytest.raises(RuntimeError, match="answered 401"):
        wait_until_ready(_client([401], seen), URL, deadline_s=60, clock=clock, sleep=clock.sleep)
    assert len(seen) == 1


def test_gives_up_at_the_deadline() -> None:
    seen: list[httpx.Request] = []
    clock = FakeClock()

    with pytest.raises(TimeoutError, match="not ready after 3 s"):
        wait_until_ready(
            _client([503] * 10, seen), URL, deadline_s=3, clock=clock, sleep=clock.sleep
        )
    assert len(seen) == 4


def test_ask_sends_the_served_model_name_and_returns_text_and_usage() -> None:
    sent: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        usage = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
        return httpx.Response(200, json={"choices": [{"text": " Cached keys."}], "usage": usage})

    http = httpx.Client(transport=httpx.MockTransport(handle))

    answer = ask(http, URL, "What is a KV cache?", max_tokens=3)

    assert sent == [
        {"model": "qwen3-8b", "prompt": "What is a KV cache?", "max_tokens": 3, "temperature": 0}
    ]
    assert answer == {
        "text": " Cached keys.",
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
    }


def test_ask_raises_on_an_error_status() -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500)))

    with pytest.raises(httpx.HTTPStatusError):
        ask(http, URL, "hi")


def _sse(*events: dict[str, Any] | str) -> bytes:
    """A server-sent event stream as vLLM writes it: one `data:` line per chunk."""
    return "".join(
        f"data: {json.dumps(event) if isinstance(event, dict) else event}\n\n" for event in events
    ).encode()


def _stream(answer: httpx.Response | Exception, seen: list[httpx.Request]) -> dict[str, Any]:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    ticks: Iterator[float] = iter([10.0, 10.2, 10.23, 10.27])

    async def run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            return await stream_one(
                http, URL, "run-n1-00", 3, clock=lambda: next(ticks), wall=lambda: 0.0
            )

    return asyncio.run(run())


def test_stream_notes_each_chunk_arrival_and_takes_usage_from_the_final_chunk() -> None:
    seen: list[httpx.Request] = []
    usage = {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}
    body = _sse(
        {"choices": [{"index": 0, "text": "Once"}], "usage": None},
        {"choices": [{"index": 0, "text": " upon"}], "usage": None},
        {"choices": [{"index": 0, "text": " a"}], "usage": None},
        {"choices": [], "usage": usage},
        "[DONE]",
    )

    record = _stream(httpx.Response(200, content=body), seen)

    assert record == {
        "request_id": "run-n1-00",
        "sent_at": "1970-01-01T00:00:00.000+00:00",
        "status": 200,
        "error": None,
        "token_offsets_s": [0.2, 0.23, 0.27],
        "usage": usage,
    }
    sent = json.loads(seen[0].content)
    assert seen[0].url == f"{URL}/v1/completions"
    assert sent["prompt"].startswith("[run-n1-00] ")
    assert (sent["model"], sent["max_tokens"], sent["temperature"]) == ("qwen3-8b", 3, 0)
    assert (sent["stream"], sent["ignore_eos"], sent["stream_options"]) == (
        True,
        True,
        {"include_usage": True},
    )


def test_a_refused_request_is_recorded_with_its_status_and_reason() -> None:
    record = _stream(httpx.Response(429, text="too many requests"), [])

    assert (record["status"], record["error"]) == (429, "too many requests")
    assert (record["token_offsets_s"], record["usage"]) == ([], None)


def test_a_dropped_connection_is_recorded_not_raised() -> None:
    record = _stream(httpx.ReadTimeout("no data for 120 s"), [])

    assert (record["status"], record["error"]) == (None, "ReadTimeout: no data for 120 s")


def test_prompts_are_unique_and_start_with_their_request_id() -> None:
    ids = [f"20261213T160000Z-n16-{index:02d}" for index in range(16)]
    prompts = [prompt_for(request_id) for request_id in ids]

    assert len(set(prompts)) == 16
    assert all(
        prompt.startswith(f"[{request_id}]")
        for prompt, request_id in zip(prompts, ids, strict=True)
    )


ONE_TOKEN = {"choices": [{"index": 0, "text": "Once"}], "usage": None}


def test_a_line_that_is_not_json_is_recorded_not_raised() -> None:
    record = _stream(httpx.Response(200, content=_sse(ONE_TOKEN) + b'data: {"choi'), [])

    assert record["status"] == 200
    assert record["error"].startswith("JSONDecodeError: ")
    assert record["token_offsets_s"] == [0.2]


def test_an_error_vllm_sends_mid_stream_is_recorded_with_its_message() -> None:
    body = _sse(ONE_TOKEN, {"error": {"message": "EngineCore died", "code": 500}}, "[DONE]")

    record = _stream(httpx.Response(200, content=body), [])

    assert (record["status"], record["error"]) == (
        200,
        "error from vLLM mid-stream: EngineCore died",
    )
    assert (record["token_offsets_s"], record["usage"]) == ([0.2], None)


def test_a_stream_that_ends_without_done_is_recorded_as_an_error() -> None:
    record = _stream(httpx.Response(200, content=_sse(ONE_TOKEN)), [])

    assert (record["status"], record["error"]) == (200, "stream ended without [DONE]")
