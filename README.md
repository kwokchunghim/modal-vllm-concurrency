# Modal vLLM Concurrency

**Does request-count autoscaling break when prompt lengths are mixed?**

Modal scales a Server by counting the requests in flight per container (`target_concurrency`). vLLM runs out of room when the *tokens* it holds fill the GPU's KV cache. One request can hold 300 tokens or 3,300, so the same request count can mean a GPU that is 30% full or one that is queueing. This project measures how far apart those two views get under bursty, mixed-length traffic, what it costs, and whether a fix helps.

It serves Qwen3-8B with vLLM 0.35.0 as a Modal Server on one A10 GPU. Every step is a `make` target, and each one that can spend money prints its estimate and checks it against a budget first.

[`docs/plan.md`](docs/plan.md) has the full question, a worked example and the stages. Each stage has a detailed plan in [`docs/stages/`](docs/stages/).

## Status

| Stage | What | Status |
|---|---|---|
| 1 · Foundation | Pinned versions, a cost model priced from Modal's live rates, a spend guard, and the model stored on a Modal Volume ([plan](docs/stages/stage-1.md)) | Done |
| 2 · One instrumented endpoint | vLLM on an A10 that times its own start and records its counters every second, a client that times every token, and `make smoke` to check it all ([plan](docs/stages/stage-2.md)) | Done |
| 3 · Cold-start comparison | Start from zero by phase for three variants, including Modal's memory snapshots | Next |
| 4 · Burst probe | How many short and long requests one GPU holds, then the same bursts against the autoscaler: the main question | Planned |
| 5 · Findings and teardown | Product observations, results pages, everything stopped and spend reconciled | Planned |

## Results so far (Stage 2)

From the committed smoke run, [`results/stage-2/20261213T173729Z/`](results/stage-2/20261213T173729Z/summary.md). It started from zero, with one request alone, then 4 at once, each asking for exactly 128 tokens.

| Measure | Result |
|---|---|
| Start from zero | **171.6 s** from the client's first health check to ready, 165.0 s of it inside the container. The single biggest phase is building FlashInfer's kernels: 75.8 s (46%). Stage 3 targets it. |
| KV cache capacity | **18,944 tokens**, about 35% below the planning estimate. Activations and CUDA graphs take 1.7 GiB, leaving 2.6 GiB for the cache ([memory breakdown](docs/plan.md#reference-for-the-stage-plans)). About 5 long requests (3,000 in + 300 out) fill it. |
| Time between tokens (ITL p50) | 33 ms for one stream, 36 ms with 4 at once |
| Time to first token (TTFT) | 471 ms for one request and 576 ms (p50) with 4 at once, measured at the client over the internet. Inside vLLM it is about 83 ms (p50, from Modal's stats), so most of it is network and Modal's proxy. |
| Counters | 75 samples one second apart with no gaps. They saw 4 requests running at once, and the final token totals (175 prompt, 640 generated) equal the client's. |
| Scale to zero | Back to 0 containers after the 60 s idle window |

Two smoke runs an hour apart agreed within about 2 s on every start-up phase and exactly on KV capacity ([comparison](https://github.com/kwokchunghim/modal-vllm-concurrency/pull/22)).

**Two things about Modal's own stats** (`Server.stats()`, saved with each run):
- Its request count includes health checks. It counted 159 requests, 153 of them failures: the health checks made while the container was starting.
- Its vLLM percentiles are interpolated within vLLM's histogram buckets. For example, the 3.75 s end-to-end median is just the midpoint of the 2.5–5 s bucket. Latency figures here come from the client's per-request records instead.

**Spend so far** (13 Dec 2026): $1.60 estimated in the ledger, $0.54 billed by Modal, against a $25 cap for Stages 1–5.

## How it works

```
laptop: make smoke / probe / ask                 Modal
  client ── HTTPS + proxy token ───────────────► Server "vllm-bench-server": A10, 4 cores, 32 GiB
  · polls /health until ready                      vLLM 0.35.0 serving Qwen3-8B
  · streams /v1/completions                        · times its own start-up from vLLM's log  → startup.json
  · records every token's arrival                  · reads vLLM's /metrics once a second     → metrics.jsonl
                                                   ├─ Volume vllm-bench-hf    model weights, read-only, internet off
  make runs / smoke ◄── copies the records ─────── └─ Volume vllm-bench-runs  one folder per container
```

- **The Server starts from zero** on the first request and stops after 60 s idle. `max_containers` is 1 until Stage 4, as a spending limit.
- **Requests use `/v1/completions` with streaming.** Each prompt starts with a unique ID so vLLM's prefix cache can't reuse another request's work. Each asks for a fixed number of tokens, ignoring end-of-text.

## Reproduce it

You need [uv](https://docs.astral.sh/uv/) and a Modal account logged in on this machine ([Modal's guide](https://modal.com/docs/guide)). Clone the repository, then:

```bash
make setup           # install, add git hooks, check pinned versions and the Modal login
make proxy-token     # once: a token for calling the authenticated Server, written to .env (never committed)
make weights         # once: copy Qwen3-8B into a Modal Volume on a CPU, about $0.01
make weights-verify  # read every model file from the Volume with internet off, about $0.002
make smoke           # the whole Stage 2 check end to end, about $0.26; stops the app afterwards
make ps              # confirm no project app is running
```

The costs are planned upper bounds; real runs have billed well under them. The model Volume costs about $1.38 a month while it is kept.

| Purpose | Commands |
|---|---|
| Budget | `make rates` refreshes Modal's prices; `make cost` prices every planned run; `make spend` shows the ledger next to Modal's bill |
| Model | `make manifest` refreshes the pinned model's file list; `make weights` and `make weights-verify` store and check them on the Volume |
| Server | `make deploy` (no GPU runs until a request arrives); `make ask` sends one prompt |
| Measure | `make probe N="1 4 16"` sends rounds of requests at once and reports TTFT and ITL; `make runs` copies each container's records and prints them; `make smoke` runs the full check |
| Stop | `make ps` lists this project's apps; `make stop` stops them and confirms none remain |

`make help` lists every target.

## Results files

| Path | In git? | What it holds |
|---|---|---|
| `results/spend_ledger.jsonl` | yes | One line per approved paid run, with its estimate. The budget check reads it. |
| `results/stage-2/<run-id>/summary.md` | yes | A smoke run's checks, start-up phases, KV capacity, latency, counters and Modal's stats |
| `results/stage-2/<run-id>/requests.jsonl` | yes | One line per request: send time, every token's arrival time, token counts, status, error |
| `results/stage-2/<run-id>/startup.json`, `metrics.jsonl` | yes | The container's start-up phases, and vLLM's counters once a second |
| `results/stage-2/<run-id>/modal_stats.json` | yes | Modal's `Server.stats()` for the run |
| `results/runs/`, `results/probes/` | no | Local working copies from `make runs` and `make probe` |
| `configs/rates.json`, `configs/model_manifest.json` | yes | The snapshot of Modal's prices behind every estimate, and the pinned model's file list |

Only results that a doc or pull request cites are committed, each in its own `results/stage-<n>/<run-id>/` folder with its raw data.

## Development

`make check-all` runs formatting, linting, strict type checks, unit and integration tests, and a build; the pre-push hook runs it too. Tests are offline and free. Anything that calls Modal is a `make` target with a budget check.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branch and pull request workflow, and [`SECURITY.md`](SECURITY.md) to report a problem. Licensed under [MIT](LICENSE).
