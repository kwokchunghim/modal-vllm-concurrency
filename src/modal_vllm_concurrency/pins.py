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
