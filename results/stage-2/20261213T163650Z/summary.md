# Stage 2 smoke test 20261213T163650Z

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

Client: first health check to ready, **173.1 s**.

Container `ta-01M9R47AQ8TJ4M02GKGPR7B98R`, started 2026-12-13T16:36:56.574+00:00:

| Phase | Seconds |
|---|---|
| imports | 12.3 |
| engine_start | 26.3 |
| weights | 9.3 |
| torch_compile | 20.9 |
| profile_run | 1.9 |
| flashinfer_jit | 76.3 |
| cuda_graphs | 12.6 |
| kv_cache | 5.9 |
| http_server | 1.7 |
| **container total** | **167.1** |

KV cache capacity: **18,944 tokens**.

## Requests (128 output tokens each)

| Round | Sent | Completed | Failed | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) |
|---|---|---|---|---|---|
| cold, N=1 | 1 | 1 | 0 | 593 / 593 | 33 / 34 |
| warm, N=4 | 4 | 4 | 0 | 539 / 613 | 36 / 39 |

## Container counters

77 samples over 76 s, longest gap 1.0 s; peak running 4, waiting 0, kv cache 4.1%; missing: none.
Totals at the end: 175 prompt tokens, 640 generated.

## Modal's view

From `Server.stats()` over the run (recorded, not checked):

```json
{
  "since": "2026-12-13 16:36:50.913917+00:00",
  "until": "2026-12-13 16:41:15.855583+00:00",
  "request_count": 160,
  "request_count_by_status_code": {
    "200": 6,
    "500": 154
  },
  "request_rate_per_second": 0.6039065220784813,
  "request_percentile_stats": {
    "Request latency 5xx (s)": {
      "unit": "seconds",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 5.2256500000000004e-05
        },
        {
          "percentile": 90.0,
          "value": 6.357830000000001e-05
        },
        {
          "percentile": 99.0,
          "value": 8.567277e-05
        }
      ]
    },
    "Request latency 2xx (s)": {
      "unit": "seconds",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 4.7759411735
        },
        {
          "percentile": 90.0,
          "value": 4.9543618
        },
        {
          "percentile": 99.0,
          "value": 4.9549395739
        }
      ]
    }
  },
  "container_started_count": 1,
  "container_error_count": 0,
  "container_creating_at_end_count": 0,
  "container_total_count": 1,
  "container_percentile_stats": {
    "Startup time (s)": {
      "unit": "seconds",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 171.089663
        },
        {
          "percentile": 90.0,
          "value": 171.089663
        },
        {
          "percentile": 99.0,
          "value": 171.089663
        }
      ]
    },
    "GPU utilization (%)": {
      "unit": "percentage",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 0.0
        },
        {
          "percentile": 90.0,
          "value": 11.400000000000006
        },
        {
          "percentile": 99.0,
          "value": 100.0
        }
      ]
    },
    "CPU usage (cores)": {
      "unit": "cores",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 1.0274640468970107
        },
        {
          "percentile": 90.0,
          "value": 2.029972783899441
        },
        {
          "percentile": 99.0,
          "value": 3.047640740898895
        }
      ]
    },
    "Memory usage (GiB)": {
      "unit": "GiB",
      "percentiles": [
        {
          "percentile": 50.0,
          "value": 3.0892715454101562
        },
        {
          "percentile": 90.0,
          "value": 3.237323760986328
        },
        {
          "percentile": 99.0,
          "value": 4.181389923095708
        }
      ]
    }
  },
  "inference": {
    "engine": "vllm",
    "status": "available",
    "percentile_stats": {
      "time_to_first_token": {
        "unit": "seconds",
        "percentiles": [
          {
            "percentile": 50.0,
            "value": 0.09
          },
          {
            "percentile": 90.0,
            "value": 0.2125
          },
          {
            "percentile": 99.0,
            "value": 0.24625000000000002
          }
        ]
      },
      "end_to_end_latency": {
        "unit": "seconds",
        "percentiles": [
          {
            "percentile": 50.0,
            "value": 3.75
          },
          {
            "percentile": 90.0,
            "value": 4.75
          },
          {
            "percentile": 99.0,
            "value": 4.975
          }
        ]
      }
    },
    "scalar_stats": {
      "cached_input_tokens_per_second": 0.0,
      "output_tokens_per_second": 0.0,
      "input_tokens_per_second": 0.0
    }
  }
}
```
