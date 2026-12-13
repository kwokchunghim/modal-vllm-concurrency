from __future__ import annotations

from modal_vllm_concurrency.server import vllm_command


def test_vllm_command_serves_the_pinned_model_where_modal_expects_it() -> None:
    assert vllm_command() == [
        "vllm",
        "serve",
        "Qwen/Qwen3-8B",
        "--revision",
        "b968826d9c46dd6066d109eabc6255188de91218",
        "--served-model-name",
        "qwen3-8b",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.9",
    ]
