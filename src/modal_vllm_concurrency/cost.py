"""Cost arithmetic: resources x seconds x rates. No file or network access."""

from __future__ import annotations

from dataclasses import dataclass

from modal_vllm_concurrency.rates import Rates

SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True, slots=True)
class Resources:
    """What one container reserves. Modal bills CPU and memory on top of any GPU."""

    cpu_cores: float
    memory_gib: float
    gpu: str | None = None


def hourly_cost(resources: Resources, rates: Rates) -> float:
    gpu = rates.gpu_hour_cost(resources.gpu) if resources.gpu else 0.0
    cpu = resources.cpu_cores * rates.cpu_core_hour
    memory = resources.memory_gib * rates.mem_gib_hour
    return gpu + cpu + memory


def run_cost(
    resources: Resources,
    rates: Rates,
    *,
    busy_container_seconds: float,
    containers: int = 1,
    scaledown_window_s: float = 0.0,
) -> float:
    """Cost of a run, including each container's idle time before it shuts down.

    `busy_container_seconds` is summed over containers. Each container then stays up,
    idle and billed, for `scaledown_window_s` after its last request.
    """
    if busy_container_seconds < 0 or containers < 0 or scaledown_window_s < 0:
        raise ValueError("seconds and container counts must not be negative")
    billed_seconds = busy_container_seconds + containers * scaledown_window_s
    return billed_seconds * hourly_cost(resources, rates) / SECONDS_PER_HOUR


def storage_cost(gib: float, months: float, rates: Rates) -> float:
    if gib < 0 or months < 0:
        raise ValueError("storage size and duration must not be negative")
    return gib * months * rates.volume_gib_month
