# Stage 2 plan: One instrumented endpoint

The top-level plan is in `docs/plan.md`. This is the detailed plan for Stage 2 only.

## Context

Stage 1 is done (#4, #9–#13 merged). We have:
- pinned versions;
- a cost model and a spend guard (`approve <run>`, which records each run in the spend ledger);
- `make spend`, which shows Modal's bill;
- Qwen3-8B on Volume `vllm-bench-hf`, checked offline.

Nothing serves the model yet. Spend so far is $0.014 of the $25 cap.

Stages 3 and 4 need a **measuring instrument**. That is one Modal Server running vLLM on an A10, which can tell us:
1. **How long a start from zero takes, phase by phase.** Stage 3 compares this across variants. Stage 4 needs it as the "time to start" half of scale-out delay.
2. **What vLLM is doing inside each container, every second:** cache fill, requests running and waiting, evictions. That is the token-capacity side of the main question.
3. **What users see:** time to first token (TTFT) and the gap between tokens (ITL), measured by the client.

Stage 2 builds that instrument and proves it works with one automated smoke test. It does not run any experiment.

## Goals

| # | Goal | Why it matters later |
|---|---|---|
| G1 | An authenticated Modal Server serving Qwen3-8B with vLLM 0.35.0 on one A10. It loads weights from the Volume with Hugging Face downloads switched off and scales to zero after 60 s idle. | The thing every later run measures |
| G2 | Each container records when each start-up phase began and ended, and the KV cache capacity vLLM reports | Stage 3's start-time table; Stage 4's "time to start"; checks the ~29k-token estimate in `docs/plan.md` |
| G3 | Each container records vLLM's counters once a second and saves them to a Volume, one file per container | Stage 4 needs per-container data. The public URL reaches an arbitrary container, so polling it can't give that. |
| G4 | A client that streams completions and records TTFT, ITL and token counts for each request. Every prompt starts with a unique prefix, and output length is fixed. | Stage 4's latency numbers. A unique start stops vLLM's prefix cache from making repeated prompts nearly free. |
| G5 | `make smoke` runs the whole check: cold request, warm streams, records collected, counters present, back to 0 containers | The stage's acceptance test, and something to re-run whenever versions change |

**Not in Stage 2:**
- no variants (`eager`, `snapshot`) and no compile cache: Stage 3;
- no bursts and no autoscaler changes: Stage 4;
- `max_containers` stays at 1.

## How it works

```
make smoke ─► client (laptop)                         Modal App "vllm-bench-server" (deployed)
               ├─ polls /health until 200 ───────────► Server class, A10, 4 cores, 32 GiB
               │   (503 while no container is ready)    ├─ @enter: notes start time, launches `vllm serve`,
               ├─ streams /v1/completions                │   reads its log lines and times each phase
               │   records TTFT, ITL, tokens             ├─ thread: reads localhost:8000/metrics once a second
               └─ make runs: copies container records    ├─ Volume vllm-bench-hf  (weights, read-only)
                  into results/runs/<task-id>/           └─ Volume vllm-bench-runs (/runs/<task-id>/startup.json,
                                                                                     metrics.jsonl)
```

### Fixed choices

**Image**
- `nvidia/cuda:13.5.1-devel-ubuntu24.04` with Python 3.12. Torch 2.14 (pinned by vLLM 0.35.0) ships CUDA 13 libraries, and Modal's GPU driver (620.x) supports CUDA 13. A devel image, because vLLM's FlashInfer kernels can need `nvcc` at runtime, as in Modal's own vLLM example.
- Installed with `uv_pip_install("vllm==0.35.0", "huggingface_hub[hf_xet]==2.7.0")`.
- Our package is added with `add_local_python_source`, so the code that runs in the container is unit-tested locally.

**Server**

```
@app.server(gpu="A10", cpu=4, memory=32768, min_containers=0, max_containers=1,
            scaledown_window=60, startup_timeout=20*60, port=8000)
```
- `target_concurrency` is left unset in Stage 2. It is Stage 4's variable.
- `max_containers=1` stays as a hard spending limit. Modal's Servers guide recommends leaving it out for a single container, because it blocks a replacement container during a redeploy. That doesn't affect us: `make smoke` always deploys while no container is running.
- Proxy auth is on (the default).
- `startup_timeout` defaults to 30 s, far too short for vLLM. It starts at 20 minutes; PR 4 lowers it to 6 minutes, about twice the measured 169 s start.

**vLLM**

```
vllm serve Qwen/Qwen3-8B --revision <pin> --served-model-name qwen3-8b
  --host 0.0.0.0 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.90
```
- Environment: `HF_HUB_CACHE=/hf-cache` and `HF_HUB_OFFLINE=1`.
- Defaults are kept: compilation, CUDA graphs and prefix caching. That's the `graphs` variant from `docs/plan.md`.

**Requests**
- Sent to `/v1/completions`, not chat. There's no chat template and no Qwen3 "thinking" output, so the input is exactly the prompt.
- Each request sets `stream: true`, `stream_options.include_usage: true`, a fixed `max_tokens` and `ignore_eos: true`, so output length is controlled.

**Auth**
- A Modal **proxy token**, sent as `Modal-Key` and `Modal-Secret` headers.
- Stored only in `.env`, which is gitignored. It is never printed or committed.

**Phases**, read from vLLM 0.35.0's own log lines (as printed in PR 3's first start):

| Phase | What happens | Ends at the line |
|---|---|---|
| (waiting for a container) | Modal finds a GPU and starts the container | our code starts (client's view only) |
| `imports` | Python starts; vLLM's API server imports | `non-default args:` |
| `engine_start` | Config read; engine process started | `Initializing a V1 LLM engine` |
| `weights` | CUDA set up; weights read from the Volume | `Model loading took` |
| `torch_compile` | torch.compile builds the model's kernels | `torch.compile took` |
| `profile_run` | First test pass on the GPU | `flashinfer.jit: Building JIT module` |
| `flashinfer_jit` | FlashInfer compiles its sampler with `nvcc` | `Available KV cache memory` |
| `cuda_graphs` | CUDA graphs recorded | `Graph capturing finished` |
| `kv_cache` | KV cache allocated; warm-up | `init engine (profile, create kv cache, warmup model) took` |
| `http_server` | HTTP server starts listening | `Application startup complete.` |
| (routing) | Modal sends traffic to the container | the client's first 200 (client's view only) |

The container times each line as it arrives. A phase whose line never appears is listed as missing, and its time goes to the next phase, named `a+b`. KV capacity comes from the line `GPU KV cache size: %s tokens`.

The laptop and the container keep separate clocks, both synced over the network. Differences should be tens of milliseconds, and the results say so.

### New make targets

| Target | Does | Spend |
|---|---|---|
| `make proxy-token` | Creates a proxy token once and writes it to `.env` without printing the secret | $0 |
| `make deploy` | Deploys the server app. No container runs until a request arrives. | $0 |
| `make ask` | Budget check, wait until ready, one completion | about $0.26 if it starts a container |
| `make runs` | Copies container records from Volume `vllm-bench-runs` into `results/runs/` (a local copy that git ignores) and prints each start-up | $0 |
| `make probe N=4` | Budget check, then N concurrent streams per round (`N="1 4 16"` for several rounds), with TTFT and ITL saved | about $0.26 if it starts a container |
| `make smoke` | Budget check, deploy, then the full Stage 2 check end to end | about $0.26 |

Each target that can start a GPU container runs `approve` first. Deploying alone costs nothing while `min_containers=0`.

### Cost

- One start from zero plus a few requests is planned as 600 s busy plus the 60 s idle tail: **$0.26**.
- PRs 3–7 each use one, so about **$1.30**, plus image builds (shown on the bill).
- That replaces the top-level guess of about $1.
- `planned_runs.py` gains a `boot` run for Stage 2. `make cost` and its tests are updated to the new total.

## PRs, merged in order

Every PR has:
- a "Modal mechanics in this PR" section;
- a "Try it yourself" line that uses only `make` targets;
- a test plan with live checks marked;
- green CI and `make check-all` passing.

Every live PR ends with `make stop`, then `make ps` showing 0.

### PR 1 · `docs/stage-2-plan` — the Stage 2 plan
- **Problem:** Stage 2 has no agreed plan, and the rule says a stage plan comes before code.
- **What's possible afterwards:** reviewers can see the scope, the PR order and the definition of done.
- **Changes:**
  - `docs/stages/stage-2.md`, which is this plan.
  - `docs/plan.md`: Stage 2's cost becomes about $1.50. Stage 5 lists a `make` target that deletes the Volume, with a confirmation prompt.
- **On Modal afterwards:** nothing new. **Spend:** $0.
- **Done when:** the docs are merged.
- **Test plan:** `make check-all`; the doc's facts match the code (`pins.py` and the SDK signatures quoted).

### PR 2 · `feat/proxy-token` — a credential for calling authenticated endpoints
- **Problem:** Servers reject unauthenticated calls with 401. We don't want to turn auth off, and the repo has no safe way to hold a credential.
- **What's possible afterwards:** local code can authenticate to this workspace's Servers without exposing the secret.
- **Changes:**
  - `proxy_token.py`: `make proxy-token` calls Modal's Python API (`Workspace.proxy_tokens.create`), so the secret never appears in command output. It writes `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` to `.env` (mode 600), then allows the token in the environment Servers deploy to. Re-running creates no second token; it only makes sure the stored one is allowed.
  - `auth_headers()` reads the environment first, then `.env`, and fails clearly, naming any missing variable. PR 3's `client.py` uses it.
  - `.env.example` lists the variable names.
- **On Modal afterwards:** one proxy token named `vllm-bench`. **Spend:** $0.
- **Done when:**
  - `.env` holds the token and git ignores it;
  - the secret doesn't appear in any output or commit;
  - the token exists in the workspace under the name `vllm-bench` and is allowed in the deploy environment (`main`). On workspaces with role-based access control, a token allowed nowhere gets 403.
- **Test plan:**
  - Unit: `auth_headers()` builds both headers from `.env`, and environment variables win over it; a missing variable gives an error naming it; storing appends to `.env`, sets mode 600 and refuses to overwrite a stored token; a fresh setup creates, stores and allows the token; a re-run creates nothing and allows the stored token only if needed; the profile's environment wins over the workspace default.
  - Live: `make proxy-token`; `.env` is ignored by git; the token is listed in the workspace as `vllm-bench` and allowed in `main`; a second run creates nothing; no `ws-` secret appears in the command output or the diff.
- **Approval:** this creates a workspace credential, so it needs explicit approval before it runs.

### PR 3 · `feat/vllm-server` — vLLM serves Qwen3-8B on an A10
- **Problem:** the model is stored but nothing serves it.
- **What's possible afterwards:** a deployed, authenticated endpoint. It starts a GPU container on the first request, loads the model from the Volume offline, answers, and scales back to zero.
- **Changes:**
  - `server.py`: the App `vllm-bench-server` with project tags, the image, the Server class with the fixed choices above, and `@modal.exit` stopping vLLM.
  - `client.py`: `wait_until_ready()`, which polls `/health`, treats 503 as "starting" and stops at once on any other error such as 401; and `ask()`, one non-streaming completion. Uses `httpx` (new pinned dependency), which PR 6 reuses for streaming.
  - `pins.py` gets the CUDA image tag and the server settings. `planned_runs.py` gets `boot`.
  - `make deploy` and `make ask`.
- **On Modal afterwards:** App `vllm-bench-server` deployed with no containers. The image is built and cached.
- **Spend:** about $0.26, plus the image build.
- **Done when:**
  - `make deploy` succeeds and `make ps` shows the app with 0 tasks;
  - `make ask` gets a non-empty completion from a cold start;
  - the container logs show weights read from `/hf-cache` with Hugging Face downloads switched off;
  - after 60 s idle, `make ps` shows 0 tasks;
  - `make stop` leaves 0 apps.
- **Test plan:**
  - Unit: `wait_until_ready` retries on 503 and stops at a deadline (fake responses); the vLLM command line is built from pins (exact list).
  - Live: the checks above. Record the total cold-start time and the image build time in the PR.

### PR 4 · `feat/startup-phases` — each container times its own cold start
- **Problem:** we can see the total start time but not where it goes. Stage 3 and Stage 4 both need the phases.
- **What's possible afterwards:** each container writes `startup.json` with its task ID, the timestamp of each phase and the KV cache capacity in tokens. `make runs` brings the files home.
- **Changes:**
  - `phases.py`: pure parsing of vLLM log lines into phase events, unit-tested with lines captured from PR 3's real logs.
  - `server.py` sends vLLM's output through the parser, still printing it to the logs.
  - New Volume `vllm-bench-runs`, saved with `commit()` after start-up.
  - `make runs`.
- **On Modal afterwards:** Volume `vllm-bench-runs` holds one `startup.json` per container started.
- **Spend:** about $0.26.
- **Done when:**
  - one `make ask` from zero produces a `startup.json` with every phase in order;
  - the phases add up to within 5 s of the measured total;
  - the KV capacity is recorded and compared with the ~29k estimate (kept within ±30% or explained);
  - `STARTUP_TIMEOUT_S` is lowered from the 20-minute guess to about twice the slowest measured start.
- **Test plan:**
  - Unit: each real log line becomes the right event; unrelated lines are ignored; a missing phase is reported, not filled with zero; the events become ordered durations.
  - Live: the checks above, with the phase table pasted in the PR.

### PR 5 · `feat/container-counters` — vLLM's counters, once a second, per container
- **Problem:** with several containers behind one URL, polling `/metrics` from outside reaches a random container. Stage 4 needs each container's cache fill and queue on one timeline.
- **What's possible afterwards:** every container appends a line per second to `metrics.jsonl`. Each line has a timestamp, `vllm:kv_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, the requests waiting for KV cache room (`num_requests_waiting_by_reason{reason="capacity"}`), `num_preemptions` and token counts. `make runs` prints one summary line per container: samples, longest gap, peaks.
- **Changes:**
  - `counters.py`: pure parsing of the Prometheus text format for the chosen series, tested with a `/metrics` snapshot captured from PR 3's server.
  - `server.py` runs a sampler thread that reads localhost once a second. A separate thread commits every 10 s, because a commit takes seconds and would leave a gap in the samples. A final commit runs on exit.
  - The start-up save moves to that commit thread too: in PR 4's live run its commit took about 4 s on the log-copy thread, holding back vLLM's log lines meanwhile.
- **On Modal afterwards:** `metrics.jsonl` sits next to each `startup.json`.
- **Spend:** about $0.26.
- **Done when:**
  - during `make ask`'s request, the counters show `num_requests_running` ≥ 1 and cache use above 0 (warm concurrent requests are PR 6's check, where the counters must reach N);
  - no gap between samples is longer than 2 s;
  - the file is complete after the container scales down, because of the final commit on exit.
- **Test plan:**
  - Unit: the parser reads each chosen series from the real snapshot; missing series are reported; label variants (`model_name=...`) are handled; the gap check flags a 3 s hole.
  - Live: the checks above.

### PR 6 · `feat/streaming-client` — TTFT and ITL from the user's side
- **Problem:** we know what the container does, not what a user sees.
- **What's possible afterwards:** `make probe N=4` sends N concurrent streaming requests and writes `results/probes/<run-id>/requests.jsonl`. Each line has send time, first-token time, every token's arrival time, token counts, status and error. It prints p50 and p95 TTFT and ITL. `N="1 4 16"` runs one round after another in the same budget-checked session.
- **Changes:**
  - `client.py`: an async streaming client using `httpx` (added in PR 3); prompts that start with a unique run and request ID; `ignore_eos` with a fixed `max_tokens`.
  - `latency.py`: pure TTFT, ITL and percentile maths.
  - `make probe`.
- **On Modal afterwards:** nothing new. **Spend:** about $0.26.
- **Done when:**
  - with N=4, all 4 finish with exactly `max_tokens` output tokens;
  - warm TTFT is under 1 s;
  - single-stream ITL is 20–50 ms, a sanity range: an A10 reading 16.4 GB of weights per step at about 600 GB/s gives roughly 27 ms;
  - prompt tokens match the usage the server reports;
  - the container's counters show `num_requests_running` reaching 4.
- **Test plan:**
  - Unit: TTFT, ITL and percentiles from fixed timestamps; usage taken from the final chunk; a failed request is recorded with its status, never dropped; prompts are unique across N.
  - Live: the checks above.

### PR 7 · `feat/smoke-test` — the Stage 2 acceptance test in one command
- **Problem:** each piece is checked by hand. Nothing re-checks the whole instrument after a version change.
- **What's possible afterwards:** `make smoke` does, in order:
  1. deploys and confirms 0 containers;
  2. sends one cold request and times it;
  3. sends 4 warm concurrent streams;
  4. waits for scale-down to 0;
  5. collects the records;
  6. writes `results/stage-2/<run-id>/summary.md`;
  7. fails loudly if any check fails.

  It also records Modal's own view (`Server.stats()`, including any vLLM statistics Modal collects itself) next to ours. The make target stops the app afterwards, whether the checks pass or not.

  The seven checks: started from zero; one new container recorded; every start-up phase and the KV capacity present; every request completed with exactly `max_tokens`; warm TTFT p95 under 1 s and ITL p50 within 20–50 ms; counters gap-free, with every series, the warm requests running together, and final token totals equal to the client's (a sampler that stopped early leaves no gap, but its totals fall short); back to 0 containers.
- **Changes:**
  - `smoke.py`, which orchestrates and checks, with the check logic kept pure and unit-tested;
  - `make smoke`;
  - the first committed results in `results/stage-2/<run-id>/`: `summary.md`, `requests.jsonl`, the container's `startup.json` and `metrics.jsonl`, and `modal_stats.json`;
  - git ignores `results/runs/` and `results/probes/`, which are local working copies. Results a doc or PR cites are committed in a self-contained `results/stage-<n>/<run-id>/` folder.
- **On Modal afterwards:** the same app, scaled to 0, then stopped.
- **Spend:** about $0.26.
- **Done when:** `make smoke` passes end to end once, and its summary shows:
  - the cold-start phase table;
  - KV capacity;
  - warm TTFT and ITL;
  - sent = completed + failed;
  - counters present with no gaps;
  - containers back to 0.
- **Test plan:**
  - Unit: each check passes on good fixture data and fails with a clear message on bad data (a missing phase, a counter gap, a request that never completed, containers still running).
  - Live: `make smoke`, then `make spend` (once the bill includes the run, it is at or below the ledger's estimates), then `make ps` showing 0.

## Stage 2 definition of done

1. `make check-all` passes, and all 7 PRs are merged with green CI and human approval.
2. `make smoke` passes from a clean state, and its committed summary contains the phase table, KV capacity, TTFT and ITL.
3. Every container started since PR 5 left a `startup.json` and a gap-free `metrics.jsonl`. (PR 3's container ran before records existed; PR 4's saved only `startup.json`.)
4. No secret appears in any commit or output. `.env` is ignored.
5. `make spend`: every Stage 2 run is in the ledger, and once the bill includes the last run, it is at or below the ledger's estimated total. Each entry is a planned upper bound (600 s busy) and real runs are shorter, so the bill comes in under it. The total stays under $3 for the stage.
6. `make ps` shows 0 apps at the end.

## Risks

| Risk | Plan |
|---|---|
| The vLLM 0.35.0 image fails to build or run on Modal (CUDA 13 base, FlashInfer) | Try the runtime image and match the CUDA minor version to torch's. If it still fails, stop and ask about pinning vLLM to the version in Modal's latest example (0.21.0), since that changes a project pin. |
| Out of memory on the A10 at 0.90 and 8192 | Lower `--gpu-memory-utilization` to 0.85, then `--max-model-len` to 4096. Record the change. |
| A cold start takes longer than expected | `startup_timeout` is 6 min, about twice the measured start, and the phase log shows where the time goes |
| `MODAL_TASK_ID` is missing | The SDK reads it in `server_manager.py`, so it exists. Fall back to the hostname. |
| Volume commits from a running Server | Commit on a timer and on exit. PR 5's live check confirms the file is complete after scale-down. |
| A stray request starts a GPU | Auth is required, `max_containers=1`, the 60 s scale-down, and `make stop` at the end of every session |

## Facts checked while planning (12 Dec 2026)

- **`@app.server` in modal 1.7.0:**
  - It also has `max_concurrency`, which caps each container and returns 429 above the cap.
  - `startup_timeout` defaults to 30 s.
  - The Server has `get_url()`, `stats()`, `metrics.export()`, `autoscaler.update()` and `_experimental_list_containers()`.
  - The guide says a request with no live container gets 503 and triggers the start from zero.
- **Auth:** proxy tokens go in the `Modal-Key` and `Modal-Secret` headers, or `Authorization: Bearer wk-…`. `modal workspace proxy-tokens create` makes one.
- **vLLM 0.35.0:** released 8 Dec 2026; Python 3.11–3.14; pins torch 2.14.0 (CUDA 13 wheels). The phase log lines above are taken from the v0.35.0 source.
- **Modal's vLLM example:** uses `nvidia/cuda:12.9.0-devel-ubuntu22.04` and vLLM 0.21.0, `startup_timeout=10 min`, `/health` polling with 503 retries, and a compile-cache Volume (Stage 3's variable).

## Verification

Each PR's live checks run through `make` targets, and their output is recorded in the PR. The stage-level check is one clean `make smoke`, then `make spend`, then `make ps`.

## After Stage 2

Review the smoke summary: phase table, KV capacity, TTFT and ITL. Then write the Stage 3 plan.
