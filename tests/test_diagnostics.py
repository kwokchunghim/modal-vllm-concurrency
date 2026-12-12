from __future__ import annotations

from modal_vllm_concurrency.diagnostics import run_diagnostics
from modal_vllm_concurrency.testing import FakeModelClient


def test_diagnostics_probes_model_boundary() -> None:
    client = FakeModelClient({"diagnostic probe": "ready"})

    report = run_diagnostics(client)

    assert report.status == "ok"
    assert report.profile == "python-core"
    assert report.model == "deterministic-fake"
    assert report.model_probe == "ready"
    assert client.requests[0].max_output_tokens == 16
