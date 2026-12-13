"""Time a container's start-up from vLLM's own log lines.

The Server copies vLLM's output line by line, noting when each line arrived. A phase ends
at the first line containing its marker; it starts where the previous phase ended. The
first phase starts when the container's code starts. Markers are vLLM 0.35.0's wording.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import IO, Any, Final


@dataclass(frozen=True)
class Phase:
    name: str
    ends_at: str  # text of the vLLM log line that ends this phase


PHASES: Final = (
    Phase("imports", "non-default args:"),  # Python starts; vLLM's API server imports
    Phase("engine_start", "Initializing a V1 LLM engine"),  # config read; engine process up
    Phase("weights", "Model loading took"),  # CUDA set up; weights read from the Volume
    Phase("torch_compile", "torch.compile took"),  # torch.compile builds the model's kernels
    Phase("profile_run", "flashinfer.jit: Building JIT module"),  # first test pass on the GPU
    Phase("flashinfer_jit", "Available KV cache memory"),  # FlashInfer compiles its sampler
    Phase("cuda_graphs", "Graph capturing finished"),  # CUDA graphs recorded
    Phase("kv_cache", "init engine (profile, create kv cache"),  # KV cache allocated; warm-up
    Phase("http_server", "Application startup complete."),  # HTTP server listening
)

_KV_TOKENS = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="milliseconds")


@dataclass
class StartupLog:
    """The phases seen so far, from log lines fed in with the time each one arrived."""

    started_at: float
    ended: dict[str, float] = field(default_factory=dict)
    kv_cache_tokens: int | None = None

    def feed(self, line: str, at: float) -> None:
        for phase in PHASES:
            if phase.name not in self.ended and phase.ends_at in line:
                self.ended[phase.name] = at
        match = _KV_TOKENS.search(line)
        if match and self.kv_cache_tokens is None:
            self.kv_cache_tokens = int(match.group(1).replace(",", ""))

    @property
    def ready(self) -> bool:
        return PHASES[-1].name in self.ended

    def missing(self) -> list[str]:
        return [phase.name for phase in PHASES if phase.name not in self.ended]

    def durations(self) -> list[tuple[str, float, float]]:
        """(name, seconds, end time) per phase, in start-up order.

        A phase whose line never appeared is not given zero seconds: its time goes to the
        next phase that did appear, named "a+b".
        """
        rows: list[tuple[str, float, float]] = []
        previous, skipped = self.started_at, []
        for phase in PHASES:
            if phase.name not in self.ended:
                skipped.append(phase.name)
                continue
            end = self.ended[phase.name]
            rows.append(("+".join([*skipped, phase.name]), end - previous, end))
            previous, skipped = end, []
        return rows

    def record(self, task_id: str) -> dict[str, Any]:
        rows = self.durations()
        ready_at = self.ended.get(PHASES[-1].name)
        return {
            "task_id": task_id,
            "started_at": _iso(self.started_at),
            "ready_at": _iso(ready_at) if ready_at is not None else None,
            "total_s": round(ready_at - self.started_at, 3) if ready_at is not None else None,
            "phases": [
                {"name": name, "seconds": round(seconds, 3), "ended_at": _iso(end)}
                for name, seconds, end in rows
            ],
            "missing": self.missing(),
            "kv_cache_tokens": self.kv_cache_tokens,
        }


def follow(
    lines: Iterable[bytes],
    out: IO[bytes],
    startup: StartupLog,
    on_ready: Callable[[StartupLog], None],
    clock: Callable[[], float],
) -> None:
    """Copy every line to `out`, timing phases until vLLM is ready, then call `on_ready` once.

    Copying never stops: vLLM would block once the pipe's buffer filled.
    """
    for raw in lines:
        out.write(raw)
        out.flush()
        if startup.ready:
            continue
        startup.feed(raw.decode(errors="replace"), clock())
        if startup.ready:
            try:
                on_ready(startup)
            except Exception:  # a failed save must not stop the copying
                traceback.print_exc()


def format_record(record: dict[str, Any]) -> str:
    """A start-up record as a phase table."""
    total = record["total_s"]
    kv = record["kv_cache_tokens"]
    lines = [
        f"{record['task_id']}  started {record['started_at']}  "
        f"ready after {f'{total:.1f} s' if total is not None else '(never)'}  "
        f"KV cache {f'{kv:,} tokens' if kv is not None else '(not reported)'}"
    ]
    lines += [f"  {row['name']:<16} {row['seconds']:7.1f} s" for row in record["phases"]]
    lines.append(f"  missing: {', '.join(record['missing']) or 'none'}")
    return "\n".join(lines)
