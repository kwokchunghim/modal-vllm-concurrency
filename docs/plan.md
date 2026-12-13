# Modal + vLLM: does request-count autoscaling break under mixed prompt lengths?

This is the top-level plan: what the project is, why it is worth doing, how it works, and its stages. Before each stage starts, it gets its own detailed plan in `docs/stages/`, covering files, tests, commands and cost.

## What

A customer-style proof of concept. One open LLM is served on Modal with vLLM. It receives bursty traffic with mixed prompt lengths, and the project measures where latency and cost go wrong.

The question: **two separate systems decide how fast a request is answered, and they count different things.**

```
client ──► Modal (autoscaler: "how many requests are in flight per container?")
              └──► container ──► vLLM (scheduler: "how many tokens fit on this GPU?")
```

Modal adds containers when the number of in-flight *requests* per container passes a configured target (`target_concurrency`). vLLM runs out of room when the *tokens* it holds fill the GPU's memory. One request can be 300 tokens or 3,300 tokens, so the same request count can mean very different loads.

**Worked example.** The setup is an 8B model on a 24 GB GPU, with room for 18,944 tokens (measured in Stage 2).

| 16 requests in flight | Tokens held | Fits? | What Modal's autoscaler sees |
|---|---|---|---|
| short (200 in + 150 out) | ~5,600 | yes, 30% full | 16 |
| long (3,000 in + 300 out) | ~52,800 | no, only ~5 fit; the rest queue | 16 |

The autoscaler gets the same signal, and users get the opposite outcome. A target tuned on short traffic never scales out for a long burst. A target tuned on long traffic (about 5) spreads 16 short requests over four GPUs when one holds them at 30% full. The project measures how bad this is, prices it, and tests a fix.

## Why

- **It is a real deployment decision.** Every team serving an LLM on a request-count autoscaler has to pick a concurrency target. Mixed prompt lengths make that choice a trade-off between tail latency and idle GPUs, and nobody has written that trade-off down with numbers.
- **The rest is already published.** A survey of public GitHub and blogs (13 code searches, 3 web searches, 12 Dec 2026) found:

| Already public | By |
|---|---|
| Faster vLLM cold starts on Modal with GPU snapshots | Modal's own examples and blog (~118 s → ~12 s); [Logesh Umapathi](https://logeshumapathi.com/blog/2026/05/17/vllm-serverless.html) (460 → 70 s); [Eric Ma](https://ericmjl.github.io/blog/2026/7/1/ollama-vllm-sglang-on-modal/); `CerebriumAI/examples` |
| One GPU pushed to saturation, tuning vLLM's batch settings against latency targets, on Modal | `saumitras/learn-llm-inference-labs`; `rayyanmaan/llm-inference-optimization` |
| Engine speed comparisons on Modal | `modal-labs/stopwatch`, Modal's LLM Almanac |
| **Modal's autoscaler against vLLM's token capacity under bursty mixed traffic** | **nothing found** |

  So the cold-start work here is kept short and treated as replication, and most of the effort goes to the unpublished question. "Nothing found" is the result of those searches, not proof that nobody has done it.

## Key concepts

| Concept | In one or two sentences | Stage |
|---|---|---|
| **Prefill vs decode** | Prefill reads the whole prompt in one heavy pass, and sets the wait for the first token (TTFT). Decode then emits one token per step for every active request, and sets the gap between tokens (ITL). A big prefill stalls everyone else's decode. | 2, 4 |
| **KV cache** | For every token it has seen, the model keeps intermediate results on the GPU so it does not recompute them. This is the memory that runs out: here ~147 KB per token. | 4 |
| **Queueing and preemption** | When the KV cache is full, vLLM makes new requests wait. It may also evict a running request and redo its work later. Users see a long TTFT or a stream that freezes. | 4 |
| **Cold start phases** | Start container → import libraries and start CUDA → read weights from storage → compile and capture CUDA graphs → ready. | 2, 3 |
| **GPU memory snapshot** | Modal saves the memory of a warmed-up container and restores it on later starts. This skips imports and compilation. It does not make reading weights from storage faster. | 3 |
| **`--enforce-eager`** | Skips compilation for a faster start, at the price of slower generation. It is the usual choice when snapshots are not available. | 3 |
| **Servers vs Web Functions** | Two ways to expose an HTTP app on Modal. Web Functions queue requests and have a hard per-container cap (`max_inputs`). Servers are the newer low-latency path: no queue, no cap, and a 503 while nothing is running. Modal's current vLLM examples use Servers. | 2, 4, 7 |

## How

- **One model, one GPU type, three deployment variants** (`eager`, `graphs`, `snapshot`). Each differs from the next by one flag, so any difference has one cause.
- **Measure from both sides.** The client records when each token arrives. Every container reports its own vLLM counters (cache fill, running, waiting, evictions) once a second. Putting both on one clock separates "Modal was slow to add a container" from "vLLM was full".
- **Change one thing per run.** Keep the request count and change the prompt length; keep the traffic and change the target.
- **Every action is a `make` target** that prints its cost estimate before it runs. Teardown is a target too, so every run can be reproduced.
- **Cost is tracked honestly.** That means the GPU, plus the CPU and RAM that Modal bills separately, including idle time before a container shuts down.

## Stages

### Phase 1: weekend spike (budget cap $25, expected $8–12)

**Stage 1 — Foundation** · ~1.5 h, ~$0.10
- *What:* turn an empty repo into a project with pinned versions, a cost calculator, and the model stored on Modal.
- *Why:* nothing downstream can be trusted without fixed versions and a spend guard. Storing the weights once keeps downloads out of every later timing.
- *How:* a `uv` project, `modal==1.7.0`, vLLM 0.35.0, Qwen3-8B copied to a Modal Volume, and a cost model with tests.
- *Result:* `make setup`, `make test`, `make cost` and `make weights` all work.

**Stage 2 — One instrumented endpoint** · ~3 h, ~$1.50
- *What:* a working streaming endpoint on one A10 that reports its own cold-start phases and vLLM counters.
- *Why:* this is the measuring instrument for everything else.
- *How:* a Modal Server that launches `vllm serve` and timestamps each startup phase, plus a client that measures TTFT and ITL.
- *Result:* a cold request from zero and warm requests, timed end to end, with the container shutting itself down afterwards.

**Stage 3 — Cold-start comparison, kept small** · ~2–3 h, ~$3
- *What:* each of the three variants started from zero a few times, broken down by phase, plus a check that snapshots do not slow down generation.
- *Why:* scale-out speed is half of the burst question. This part is replication, so it stays minimal.
- *How:* add the snapshot variant following Modal's current pattern, then three measured starts per variant.
- *Result:* one table of start time by phase for the three variants, placed beside the published numbers with the reason for any difference.
- *Known risk:* nobody has published snapshots on vLLM 0.35. Two attempts are allowed, then Stage 4 goes ahead without snapshots.

**Stage 4 — Burst probe** · ~3–4 h, ~$3 — the new work
- *What:* the worked example above, measured. First, how many short and how many long requests one GPU really holds. Then the same burst by request count, once short and once long, watching what the autoscaler does.
- *Why:* this is the unpublished finding.
- *How:* fixed numbers of in-flight requests, prompts of controlled length, per-container counters, and the autoscaler target changed between runs without redeploying.
- *Result:* a capacity table (short vs long), a three-run comparison with one chart per run, and scale-out delay measured as "time to decide" plus "time to start".

**Stage 5 — Findings and teardown** · ~1 h, $0
- *What:* two or three product observations, a short README, everything stopped, and spend reconciled.
- *Why:* an observation only counts if it was reproduced by hand. Candidates from reading the docs are confirmed or dropped here.
- *How:* a `make` target that deletes the model Volume, with a confirmation prompt, used only if the Volume is not kept for Phase 2. It costs about $1.38 a month while kept.
- *Result:* `docs/dx_notes.md`, the two results pages, and confirmation that nothing is running.

If time runs short, cut in this order: the generation-speed check, then the `eager` variant, then the charts. Stage 4's capacity table and first two burst runs are never cut.

### Phase 2: full benchmark (budget cap $125; re-planned after Phase 1)

**Stage 6 — Realistic traffic.** Replace hand-made bursts with a replay of Microsoft's public Azure LLM request trace, so the hostile traffic has a real, published shape.

**Stage 7 — Full comparison and a fix.** Compare static targets, warm spare containers, and Web Functions with a hard cap. Add a small controller that scales on vLLM's own cache and queue numbers instead of request count.

**Stage 8 — Customer brief.** Charts, cost per million tokens against tail latency, a decision rule a CTO can use, and the product ask for Modal.

## Ways of working

- Each stage gets a detailed plan in `docs/stages/` before any code is written.
- Each stage ships as a series of small PRs, one per logical change. Every PR needs a clear test plan, green CI and a human's approval before merging. Nobody pushes to `main` directly.
- Every tool runs through `uv`, and every Modal action is a `make` target that prints its cost estimate first.
- No Hugging Face token is needed, because Qwen3-8B is ungated.

## How each stage is checked

| Stage | Check |
|---|---|
| 1 | Offline tests pass; `make weights-verify` reads every model file from the Volume with Hugging Face downloads switched off |
| 2 | Automated smoke test: cold request, warm streams, counters present, container count back to 0 |
| 3 | The results table regenerates from raw files with one command |
| 4 | Requests sent = completed + failed; no gaps in counters; queueing visible in the long overload |
| 5 | No project app running; the spend ledger agrees with Modal's billing |

## Reference for the stage plans

Collected here so the detailed plans don't repeat the research.

- **Pins:**
  - `modal==1.7.0` (project environment)
  - `vllm` 0.35.0
  - `Qwen/Qwen3-8B` @ `b968826d…`, bf16, 16.4 GB
  - A10 at $0.99/h, or about $1.44/h with 4 cores and 32 GiB
  - vLLM flags `--max-model-len 8192 --gpu-memory-utilization 0.90`
- **Guardrails:** `min_containers=0`, `scaledown_window=60`, `max_containers=1` (3 in Stage 4), a $3 per-run cap, and a stop for review at $20 total.
- **Measurement rules:**
  - The cache-fill metric is `vllm:kv_cache_usage_perc`.
  - Cost includes CPU and RAM.
  - Snapshots are primed first, and each start is labelled `create` or `restore`.
  - Modal proxy auth stays on.
- **KV capacity, measured (Stage 2):** 18,944 tokens, 296 blocks of 64. vLLM may use 90% of the A10's 22.08 GiB, which is 19.87 GiB. Weights and runtime take 15.44 GiB, peak activations 1.19 GiB and CUDA graphs 0.54 GiB, which leaves 2.6 GiB for the cache. Without the activations and graphs it would be 4.4 GiB (about 32,000 tokens), near the ~29,000 planning estimate.
- **Traps:**
  - vLLM's prefix cache makes repeated long prompts nearly free, so every prompt must be unique from its first token.
  - The public URL reaches an arbitrary container, so each container must push its own counters.
  - A redeploy discards snapshots, so targets are changed through `Server.autoscaler.update()`.
  - Sleep level 1 needs RAM for the full weights. Fall back to level 2 if A10 hosts don't have it.
- **Snapshot fallback:** first add `TORCHINDUCTOR_COMPILE_THREADS=1`. Only if time remains, try the vLLM versions Modal's examples pin (0.11.2, 0.15.1).
- **Product-observation candidates (to confirm or drop):**
  - The concurrency docs describe only `@modal.concurrent`, while the vLLM examples use `target_concurrency`.
  - While a Server is starting, its 503 looks the same as "service does not exist".
  - There is no signal for whether a cold start created a snapshot or restored one.
  - Modal's vLLM examples pin three different old vLLM versions.
  - The autoscaler accepts request count only.
  - "Proxy" names two unrelated features: proxy auth tokens (who may call an endpoint) and Proxies (static outbound IPs, Team and Enterprise plans). `@app.server(proxy=...)` is the static-IP one; auth is `unauthenticated=`.
