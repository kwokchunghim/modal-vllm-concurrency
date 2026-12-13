"""The vLLM Server: Qwen3-8B on one A10, with weights read from the Volume and internet access off.

Deploy with `make deploy`. Nothing runs, and nothing is billed, until a request arrives.
`make ask` sends one, after the budget check. Each container times its own start-up,
then samples vLLM's counters once a second, and saves both to the runs Volume;
`make runs` copies the records home.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import modal

from modal_vllm_concurrency import pins
from modal_vllm_concurrency.counters import sample
from modal_vllm_concurrency.phases import StartupLog, follow

app = modal.App(pins.SERVER_APP, tags={"project": pins.PROJECT_TAG, "stage": "2"})

# Filled by `make weights`; deploying fails if it does not exist yet.
hf_cache = modal.Volume.from_name(pins.HF_VOLUME, version=2)
runs = modal.Volume.from_name(pins.RUNS_VOLUME, create_if_missing=True, version=2)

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


METRICS_URL = f"http://127.0.0.1:{pins.SERVER_PORT}/metrics"
COMMIT_EVERY_S = 10


def fetch_metrics() -> str:
    with urllib.request.urlopen(METRICS_URL, timeout=2) as response:
        return str(response.read().decode())


def commit_runs() -> None:
    try:
        runs.commit()
    except Exception:  # the next commit, or the one on exit, saves the same files
        traceback.print_exc()


class Recorder:
    """This container's records on the runs Volume: start-up once, then counters every second.

    Commits run on their own thread. One takes seconds, and neither the copy of vLLM's
    output nor the counters should wait for it.
    """

    def __init__(self) -> None:
        self.task_id = os.environ.get("MODAL_TASK_ID") or socket.gethostname()
        self.folder = Path(pins.RUNS_DIR) / self.task_id
        self.stopping = threading.Event()
        self.threads: list[threading.Thread] = []

    def on_ready(self, startup: StartupLog) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        record = startup.record(self.task_id)
        (self.folder / "startup.json").write_text(json.dumps(record, indent=2) + "\n")
        for target in (self.sample_counters, self.commit_periodically):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)

    def sample_counters(self) -> None:
        with (self.folder / "metrics.jsonl").open("a") as out:
            sample(fetch_metrics, out, time.time, self.stopping.wait)

    def commit_periodically(self) -> None:
        commit_runs()
        print(f"start-up record saved to {pins.RUNS_VOLUME}:/{self.task_id}/", flush=True)
        while not self.stopping.wait(COMMIT_EVERY_S):
            commit_runs()

    def finish(self) -> None:
        """Stop sampling, let the threads end, then commit everything written."""
        self.stopping.set()
        for thread in self.threads:
            thread.join(timeout=15)
        commit_runs()
        print(f"final commit to {pins.RUNS_VOLUME}:/{self.task_id}/", flush=True)


@app.server(
    image=image,
    gpu=pins.GPU,
    cpu=pins.GPU_CPU_CORES,
    memory=int(pins.GPU_MEMORY_GIB * 1024),
    volumes={pins.HF_CACHE_DIR: hf_cache.with_mount_options(read_only=True), pins.RUNS_DIR: runs},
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
    recorder: Recorder

    @modal.enter()
    def start(self) -> None:
        startup = StartupLog(started_at=time.time())
        self.recorder = Recorder()
        self.process = subprocess.Popen(
            vllm_command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        # Copy vLLM's output to the container log (fd 1), timing each line as it arrives.
        log = open(1, "wb", closefd=False)  # noqa: SIM115 - fd 1 stays open for the container
        threading.Thread(
            target=follow,
            args=(self.process.stdout, log, startup, self.recorder.on_ready, time.time),
            daemon=True,
        ).start()

    @modal.exit()
    def stop(self) -> None:
        self.recorder.finish()  # first, so the records are saved even if vLLM is slow to stop
        self.process.terminate()
        self.process.wait(timeout=30)
