"""The vLLM Server: Qwen3-8B on one A10, with weights read from the Volume and internet access off.

Deploy with `make deploy`. Nothing runs, and nothing is billed, until a request arrives.
`make ask` sends one, after the budget check.
"""

from __future__ import annotations

import subprocess

import modal

from modal_vllm_concurrency import pins

app = modal.App(pins.SERVER_APP, tags={"project": pins.PROJECT_TAG, "stage": "2"})

# Filled by `make weights`; deploying fails if it does not exist yet.
hf_cache = modal.Volume.from_name(pins.HF_VOLUME, version=2)

image = (
    modal.Image.from_registry(pins.CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={pins.VLLM_VERSION}", f"huggingface_hub[hf_xet]=={pins.HF_HUB_VERSION}")
    .env({"HF_HUB_CACHE": pins.HF_CACHE_DIR, "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("modal_vllm_concurrency")
)


def vllm_command() -> list[str]:
    """`vllm serve` for the pinned model and revision, listening where Modal expects it."""
    return [
        "vllm",
        "serve",
        pins.MODEL_ID,
        "--revision",
        pins.MODEL_REVISION,
        "--served-model-name",
        pins.SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(pins.SERVER_PORT),
        "--max-model-len",
        str(pins.MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(pins.GPU_MEMORY_UTILIZATION),
    ]


@app.server(
    image=image,
    gpu=pins.GPU,
    cpu=pins.GPU_CPU_CORES,
    memory=int(pins.GPU_MEMORY_GIB * 1024),
    volumes={pins.HF_CACHE_DIR: hf_cache.with_mount_options(read_only=True)},
    min_containers=0,
    max_containers=pins.MAX_CONTAINERS,
    scaledown_window=pins.SCALEDOWN_WINDOW_S,
    startup_timeout=pins.STARTUP_TIMEOUT_S,
    port=pins.SERVER_PORT,
)
class VllmServer:
    # Modal marks the container ready once vLLM listens on the port, which it does only
    # after the model is loaded and warmed up.
    process: subprocess.Popen[bytes]

    @modal.enter()
    def start(self) -> None:
        self.process = subprocess.Popen(vllm_command())

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)
