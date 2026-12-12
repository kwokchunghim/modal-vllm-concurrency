from __future__ import annotations

import subprocess
import sys


def test_installed_cli_prints_gpu_container_rate_and_phase1_total() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modal_vllm_concurrency.cli", "cost"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "GPU container (A10 + 4 cores + 32 GiB): $1.4352/h" in result.stdout
    assert "of the $25 Phase 1 cap" in result.stdout
