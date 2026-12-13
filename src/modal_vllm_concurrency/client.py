"""Call the deployed vLLM Server: wait until it is ready, then send requests.

Every request carries the proxy token from `make proxy-token`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from modal_vllm_concurrency import pins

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
