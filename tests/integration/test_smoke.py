from __future__ import annotations

import json
import subprocess
import sys


def test_installed_cli_reports_pins_and_matching_modal_version() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modal_vllm_concurrency.cli", "pins"],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["modal_installed"] == payload["modal_pinned"] == "1.7.0"
    assert payload["model"] == "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
    assert payload["gpu"] == "A10"
