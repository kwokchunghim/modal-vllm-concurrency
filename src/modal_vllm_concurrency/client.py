"""Call the deployed vLLM Server: wait until it is ready, then send requests.

Every request carries the proxy token from `make proxy-token`.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from modal_vllm_concurrency import pins
from modal_vllm_concurrency.phases import iso

# While no container is ready, Modal's proxy answers 503, and that request also triggers
# the start from zero. 502 and 504 can appear while a container is coming up.
_STARTING = frozenset({502, 503, 504})


@dataclass(frozen=True, slots=True)
class Ready:
    seconds: float
    polls: int


def server_url() -> str:
    import modal

    url = modal.Server.from_name(pins.SERVER_APP, pins.SERVER_CLASS).get_url()
    if not url:
        raise RuntimeError(f"{pins.SERVER_APP} has no URL; run `make deploy` first")
    return str(url)


def wait_until_ready(
    http: httpx.Client,
    url: str,
    *,
    deadline_s: float,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Ready:
    """Poll `/health` until 200. Starting-up answers are retried; anything else fails at once."""
    started = clock()
    polls = 0
    while True:
        polls += 1
        try:
            status = http.get(f"{url}/health").status_code
        except httpx.TransportError:
            status = None
        if status == 200:
            return Ready(seconds=clock() - started, polls=polls)
        if status is not None and status not in _STARTING:
            raise RuntimeError(f"/health answered {status}; not a start-up state, so not waiting")
        if clock() - started >= deadline_s:
            raise TimeoutError(f"not ready after {deadline_s:.0f} s ({polls} polls)")
        sleep(poll_s)


def ask(http: httpx.Client, url: str, prompt: str, max_tokens: int = 64) -> dict[str, Any]:
    """One non-streaming completion; returns the text and vLLM's token counts."""
    response = http.post(
        f"{url}/v1/completions",
        json={
            "model": pins.SERVED_MODEL_NAME,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        },
    )
    response.raise_for_status()
    body = response.json()
    return {"text": body["choices"][0]["text"], "usage": body["usage"]}


def prompt_for(request_id: str) -> str:
    """A prompt that starts with its own ID.

    vLLM's prefix cache reuses whole 64-token blocks, so prompts that differ inside their
    first block never share cached work: each request costs what a fresh one would.
    """
    return f"[{request_id}] Write a long story about a lighthouse keeper."


async def stream_one(
    http: httpx.AsyncClient,
    url: str,
    request_id: str,
    max_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
    wall: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Stream one completion, noting when each chunk of tokens arrived after sending.

    A failed request comes back with its status and error, never raised and never dropped:
    a refusal, a dropped connection, a line that is not JSON, an error vLLM sends
    mid-stream (the status is already 200 by then), or a stream that ends early.
    """
    body = {
        "model": pins.SERVED_MODEL_NAME,
        "prompt": prompt_for(request_id),
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,  # always generate exactly max_tokens
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    record: dict[str, Any] = {
        "request_id": request_id,
        "sent_at": iso(wall()),
        "status": None,
        "error": None,
        "token_offsets_s": [],
        "usage": None,
    }
    started = clock()
    try:
        async with http.stream("POST", f"{url}/v1/completions", json=body) as response:
            record["status"] = response.status_code
            if response.status_code != 200:
                record["error"] = (await response.aread()).decode(errors="replace")[:300]
                return record
            done = False
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    continue
                chunk = json.loads(line.removeprefix("data: "))
                if chunk.get("error"):
                    detail = chunk["error"]
                    message = detail.get("message", detail) if isinstance(detail, dict) else detail
                    record["error"] = f"error from vLLM mid-stream: {message}"
                if chunk.get("choices"):
                    record["token_offsets_s"].append(round(clock() - started, 6))
                if chunk.get("usage"):
                    record["usage"] = chunk["usage"]  # only the final chunk carries it
            if not done and record["error"] is None:
                record["error"] = "stream ended without [DONE]"
    except (httpx.HTTPError, ValueError) as error:  # ValueError: a data line that is not JSON
        record["error"] = f"{type(error).__name__}: {error}"
    return record


async def probe_round(
    url: str,
    headers: dict[str, str],
    id_prefix: str,
    concurrency: int,
    max_tokens: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Send `concurrency` streaming requests at once; return one record per request.

    Request IDs are `<id_prefix>-<index>`, so the prefix must be unique per round.
    """
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(
        headers=headers, timeout=120, limits=limits, transport=transport
    ) as http:
        return list(
            await asyncio.gather(
                *(
                    stream_one(http, url, f"{id_prefix}-{index:02d}", max_tokens)
                    for index in range(concurrency)
                )
            )
        )
