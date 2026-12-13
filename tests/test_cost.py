from __future__ import annotations

import pytest

from modal_vllm_concurrency import pins
from modal_vllm_concurrency.cost import Resources, hourly_cost, run_cost, storage_cost
from modal_vllm_concurrency.planned_runs import PHASE1_RUNS, planned_run
from modal_vllm_concurrency.rates import Rates

RATES = Rates(
    fetched_on="2026-12-12",
    cpu_core_hour=0.0473,
    mem_gib_hour=0.008,
    volume_gib_month=0.09,
    gpu_hour={"a10g": 0.99, "l4": 0.74},
)
A10_CONTAINER = Resources(cpu_cores=4, memory_gib=32, gpu="A10")


def test_one_hour_of_a10_container_includes_cpu_and_memory() -> None:
    # $0.99 GPU + 4 x $0.0473 CPU + 32 x $0.008 memory
    assert hourly_cost(A10_CONTAINER, RATES) == pytest.approx(1.4352)
    assert run_cost(A10_CONTAINER, RATES, busy_container_seconds=3600) == pytest.approx(1.4352)


def test_idle_tail_is_billed_once_per_container() -> None:
    busy_only = run_cost(A10_CONTAINER, RATES, busy_container_seconds=3600)
    with_tail = run_cost(
        A10_CONTAINER, RATES, busy_container_seconds=3600, containers=3, scaledown_window_s=60
    )

    assert with_tail - busy_only == pytest.approx(180 * 1.4352 / 3600)  # $0.07176


def test_cpu_only_job_has_no_gpu_cost() -> None:
    cpu_job = Resources(cpu_cores=2, memory_gib=4)

    assert hourly_cost(cpu_job, RATES) == pytest.approx(2 * 0.0473 + 4 * 0.008)


def test_zero_seconds_costs_nothing() -> None:
    assert run_cost(A10_CONTAINER, RATES, busy_container_seconds=0) == 0.0


def test_negative_seconds_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        run_cost(A10_CONTAINER, RATES, busy_container_seconds=-1)


def test_unknown_gpu_is_rejected_by_name_not_priced_at_zero() -> None:
    with pytest.raises(ValueError, match="no rate for GPU 'H100'"):
        hourly_cost(Resources(cpu_cores=4, memory_gib=32, gpu="H100"), RATES)


def test_storage_for_the_model_for_one_month() -> None:
    assert storage_cost(15.3, 1, RATES) == pytest.approx(1.377)


def test_phase1_plan_fits_well_inside_the_cap() -> None:
    runs = sum(run.estimate(RATES) * run.repeats for run in PHASE1_RUNS)
    total = runs + storage_cost(15.3, 1, RATES)

    assert total == pytest.approx(6.1019, abs=1e-4)
    assert total < pins.PHASE1_CAP_USD / 2  # leaves at least half the cap for retries


def test_each_server_boot_is_approved_at_one_start_and_planned_four_times() -> None:
    boot = planned_run("boot")

    assert boot.estimate(RATES) == pytest.approx(0.2631, abs=1e-4)
    assert boot.repeats == 4
