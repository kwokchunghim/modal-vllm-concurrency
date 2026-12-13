# Stage 2 smoke test 20261213T173729Z

**PASS**: 7 of 7 checks.

| Check | Result | Problems |
|---|---|---|
| Started from zero | pass | - |
| One new container recorded | pass | - |
| Start-up phases and KV capacity | pass | - |
| Every request completed | pass | - |
| Warm TTFT and ITL in range | pass | - |
| Counters complete and gap-free | pass | - |
| Scaled back to 0 | pass | - |

## Start from zero

Client: first health check to ready, **171.6 s**.

Container `ta-01M9R7PC957GW38EBX50D9H7TR`, started 2026-12-13T17:37:35.663+00:00:

| Phase | Seconds |
|---|---|
| imports | 12.8 |
| engine_start | 24.4 |
| weights | 9.6 |
| torch_compile | 20.5 |
| profile_run | 1.9 |
| flashinfer_jit | 75.8 |
| cuda_graphs | 12.7 |
| kv_cache | 5.7 |
| http_server | 1.5 |
| **container total** | **165.0** |

KV cache capacity: **18,944 tokens**.

## Requests (128 output tokens each)

| Round | Sent | Completed | Failed | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) |
|---|---|---|---|---|---|
| cold, N=1 | 1 | 1 | 0 | 471 / 471 | 33 / 34 |
| warm, N=4 | 4 | 4 | 0 | 576 / 668 | 36 / 37 |

## Container counters

75 samples over 74 s, longest gap 1.0 s; peak running 4, waiting 0, KV cache 4.1%; missing: none.
Totals at the end: 175 prompt tokens, 640 generated.

## Modal's view

From `Server.stats()` over the run; recorded, not checked. All of it: `modal_stats.json`.

- Requests: 159 (by status: 200 × 6, 500 × 153)
- Containers: 1 started, 0 with errors
- Request latency 5xx (s): p50 5.143e-05, p90 6.339e-05, p99 9.445e-05 seconds
- Request latency 2xx (s): p50 4.783, p90 4.994, p99 4.994 seconds
- GPU utilization (%): p50 0, p90 0, p99 100 percentage
- Startup time (s): p50 169.2, p90 169.2, p99 169.2 seconds
- CPU usage (cores): p50 1.026, p90 2.032, p99 3.033 cores
- Memory usage (GiB): p50 3.1, p90 3.256, p99 4.163 GiB
- vllm (available) time_to_first_token: p50 0.08333, p90 0.09667, p99 0.09967 seconds
- vllm (available) end_to_end_latency: p50 3.75, p90 4.75, p99 4.975 seconds
- vllm (available) cached_input_tokens_per_second 0, output_tokens_per_second 0, input_tokens_per_second 0
