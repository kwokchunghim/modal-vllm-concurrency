"""Modal's prices, snapshotted from `modal billing rates --json` into configs/rates.json."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

RATES_PATH = Path("configs/rates.json")

_KEPT_KEYS = ("cpu_hour_cost", "mem_gib_hour_cost", "volume_storage_gib_month_cost")
_GPU_PREFIX = "gpu_hour_cost_"
# Modal's GPU argument says "A10"; its billing API calls the same card "a10g".
_GPU_ALIASES = {"a10": "a10g"}


@dataclass(frozen=True, slots=True)
class Rates:
    fetched_on: str
    cpu_core_hour: float
    mem_gib_hour: float
    volume_gib_month: float
    gpu_hour: dict[str, float]

    def gpu_hour_cost(self, gpu: str) -> float:
        key = gpu.lower()
        key = _GPU_ALIASES.get(key, key)
        if key not in self.gpu_hour:
            known = ", ".join(sorted(self.gpu_hour))
            raise ValueError(f"no rate for GPU {gpu!r}; known: {known}")
        return self.gpu_hour[key]


def snapshot_from_billing(raw: dict[str, Any], fetched_on: str) -> dict[str, Any]:
    """Keep only the compute and storage prices this project uses."""
    kept = {key: raw[key] for key in _KEPT_KEYS}
    kept.update({key: value for key, value in raw.items() if key.startswith(_GPU_PREFIX)})
    return {"fetched_on": fetched_on, **dict(sorted(kept.items()))}


def rates_from_snapshot(snapshot: dict[str, Any]) -> Rates:
    return Rates(
        fetched_on=str(snapshot["fetched_on"]),
        cpu_core_hour=float(snapshot["cpu_hour_cost"]),
        mem_gib_hour=float(snapshot["mem_gib_hour_cost"]),
        volume_gib_month=float(snapshot["volume_storage_gib_month_cost"]),
        gpu_hour={
            key.removeprefix(_GPU_PREFIX): float(value)
            for key, value in snapshot.items()
            if key.startswith(_GPU_PREFIX)
        },
    )


def load_rates(path: Path = RATES_PATH) -> Rates:
    return rates_from_snapshot(json.loads(path.read_text()))


def refresh_rates(path: Path = RATES_PATH) -> dict[str, Any]:
    """Fetch live prices from Modal and overwrite the snapshot file."""
    result = subprocess.run(
        [sys.executable, "-m", "modal", "billing", "rates", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    snapshot = snapshot_from_billing(json.loads(result.stdout), date.today().isoformat())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2) + "\n")
    return snapshot
