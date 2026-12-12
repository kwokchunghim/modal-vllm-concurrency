from __future__ import annotations

import json
import subprocess
import sys


def test_installed_cli_diagnostics() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modal_vllm_concurrency.cli", "diagnostics"],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["profile"] == "python-core"
    assert payload["model_probe"] == "diagnostic-ok"


# End of generated smoke tests.
