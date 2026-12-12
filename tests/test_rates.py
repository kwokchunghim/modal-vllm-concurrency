from __future__ import annotations

from modal_vllm_concurrency.rates import load_rates, rates_from_snapshot, snapshot_from_billing

# Abridged `modal billing rates --json` output: string values, extra keys we must drop.
BILLING = {
    "cpu_hour_cost": "0.04730",
    "cpu_hour_cost_sandbox": "0.141900",
    "mem_gib_hour_cost": "0.00800",
    "mem_gib_hour_cost_sandbox": "0.024000",
    "gpu_hour_cost_a10g": "0.99000",
    "gpu_hour_cost_h100": "4.29000",
    "volume_storage_gib_month_cost": "0.09000",
    "egress_gib_cost": "0.04000",
    "endpoints_some_model_prompt_mtok_cost": "0.25",
}


def test_snapshot_keeps_compute_and_storage_prices_only() -> None:
    snapshot = snapshot_from_billing(BILLING, "2026-12-12")

    assert snapshot == {
        "fetched_on": "2026-12-12",
        "cpu_hour_cost": "0.04730",
        "gpu_hour_cost_a10g": "0.99000",
        "gpu_hour_cost_h100": "4.29000",
        "mem_gib_hour_cost": "0.00800",
        "volume_storage_gib_month_cost": "0.09000",
    }


def test_rates_parse_strings_and_map_a10_to_billing_name_a10g() -> None:
    rates = rates_from_snapshot(snapshot_from_billing(BILLING, "2026-12-12"))

    assert rates.cpu_core_hour == 0.0473
    assert rates.gpu_hour_cost("A10") == 0.99
    assert rates.gpu_hour_cost("h100") == 4.29


def test_committed_snapshot_prices_the_pinned_gpu_container() -> None:
    rates = load_rates()

    assert rates.fetched_on
    assert rates.gpu_hour_cost("A10") > 0
    assert rates.cpu_core_hour > 0
    assert rates.mem_gib_hour > 0
    assert rates.volume_gib_month > 0
