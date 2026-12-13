"""Phase 1 runs as planned in docs/plan.md, for up-front cost estimates.

Durations are planning guesses, not measurements. Later stages replace them with
measured values.
"""

from __future__ import annotations

from dataclasses import dataclass

from modal_vllm_concurrency import pins
from modal_vllm_concurrency.cost import Resources, run_cost
from modal_vllm_concurrency.rates import Rates

GPU_CONTAINER = Resources(pins.GPU_CPU_CORES, pins.GPU_MEMORY_GIB, pins.GPU)
CPU_JOB = Resources(cpu_cores=2.0, memory_gib=4.0)
TAIL = pins.SCALEDOWN_WINDOW_S


@dataclass(frozen=True, slots=True)
class PlannedRun:
    key: str
    stage: int
    name: str
    resources: Resources
    busy_container_seconds: float
    containers: int
    scaledown_window_s: float
    repeats: int = 1  # how many times the run is planned; estimate() is for one

    def estimate(self, rates: Rates) -> float:
        return run_cost(
            self.resources,
            rates,
            busy_container_seconds=self.busy_container_seconds,
            containers=self.containers,
            scaledown_window_s=self.scaledown_window_s,
        )


PHASE1_RUNS = (
    # One-off CPU jobs run with `modal run`, which stops the app on exit: no idle tail.
    PlannedRun("weights-download", 1, "weights download (~5 min)", CPU_JOB, 300, 1, 0),
    PlannedRun("weights-verify", 1, "weights verify (~1 min)", CPU_JOB, 60, 1, 0),
    PlannedRun(
        "boot",
        2,
        "server start from zero + a few requests (~10 min), x4",
        GPU_CONTAINER,
        600,
        1,
        TAIL,
        repeats=4,
    ),
    PlannedRun("smoke", 2, "smoke test (~10 min)", GPU_CONTAINER, 600, 1, TAIL),
    PlannedRun(
        "cold-starts",
        3,
        "cold starts: 3 variants x 4 starts x ~3 min",
        GPU_CONTAINER,
        12 * 180,
        12,
        TAIL,
    ),
    PlannedRun(
        "generation-speed", 3, "generation-speed check: 3 x ~5 min", GPU_CONTAINER, 3 * 300, 3, TAIL
    ),
    PlannedRun(
        "probe-a", 4, "probe A: capacity, 1 container, ~12 min", GPU_CONTAINER, 720, 1, TAIL
    ),
    PlannedRun(
        "probe-b",
        4,
        "probe B: 3 bursts x ~6 min x <=3 containers",
        GPU_CONTAINER,
        3 * 3 * 360,
        9,
        TAIL,
    ),
)


def planned_run(key: str) -> PlannedRun:
    for run in PHASE1_RUNS:
        if run.key == key:
            return run
    known = ", ".join(run.key for run in PHASE1_RUNS)
    raise ValueError(f"no planned run {key!r}; known: {known}")
