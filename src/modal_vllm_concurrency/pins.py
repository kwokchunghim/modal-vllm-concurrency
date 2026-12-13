"""Fixed choices shared by every run. Change a value here and nowhere else."""

from __future__ import annotations

from typing import Final

# Every Modal App this project creates is named with this prefix and carries this tag,
# so `make ps`, `make stop` and the billing report can find exactly this project's apps.
APP_PREFIX: Final = "vllm-bench"
PROJECT_TAG: Final = "vllm-bench"

MODAL_VERSION: Final = "1.7.0"
VLLM_VERSION: Final = "0.35.0"

MODEL_ID: Final = "Qwen/Qwen3-8B"
MODEL_REVISION: Final = "b968826d9c46dd6066d109eabc6255188de91218"
GPU: Final = "A10"

# What each GPU container reserves. Modal bills CPU and memory on top of the GPU.
GPU_CPU_CORES: Final = 4.0
GPU_MEMORY_GIB: Final = 32.0
SCALEDOWN_WINDOW_S: Final = 60

PHASE1_CAP_USD: Final = 25.0
PER_RUN_CAP_USD: Final = 3.0
# Billing reports for this project start from the day the project began.
PROJECT_START: Final = "2026-12-12"

# Model weights live once on a Modal Volume, in Hugging Face's cache layout.
HF_HUB_VERSION: Final = "2.7.0"
HF_VOLUME: Final = "vllm-bench-hf"
HF_CACHE_DIR: Final = "/hf-cache"

# The vLLM Server (Stage 2). The CUDA base matches the CUDA 13.0 libraries torch 2.14 ships with.
SERVER_APP: Final = f"{APP_PREFIX}-server"
SERVER_CLASS: Final = "VllmServer"
CUDA_IMAGE: Final = "nvidia/cuda:13.0.3-devel-ubuntu24.04"
SERVED_MODEL_NAME: Final = "qwen3-8b"
SERVER_PORT: Final = 8000
MAX_MODEL_LEN: Final = 8192
GPU_MEMORY_UTILIZATION: Final = 0.90
# Modal kills a container that is not listening on its port by then (default 30 s).
# About twice the slowest measured start: 169 s from container start to vLLM listening.
STARTUP_TIMEOUT_S: Final = 6 * 60
MAX_CONTAINERS: Final = 1

# Each Server container writes /<task id>/startup.json here; `make runs` copies them home.
RUNS_VOLUME: Final = f"{APP_PREFIX}-runs"
RUNS_DIR: Final = "/runs"
