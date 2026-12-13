# Stage 1 plan: Foundation

The top-level plan is in `docs/plan.md` in the repo. This is the detailed plan for Stage 1 only.

## Context

At the start of this stage, the repo holds only the `python-core` template scaffold and Modal login works. Nothing has run on Modal and nothing has been spent: billing shows $0.00.

Every later stage depends on three things this stage provides:
1. **Fixed versions**, so a difference between two runs has one cause.
2. **A spend guard** that prices every run before it starts and records it afterwards.
3. **The model stored once on Modal**, so later start-up timings never include a 16 GB internet download.

## Purpose

Turn the empty template into a project that can safely spend money on Modal.

It introduces three Modal basics: an **App**, a **Function** and a **Volume**. It also establishes what a GPU container costs per second before Stage 2 adds one.

## Goals

| # | Goal | Why it matters later |
|---|---|---|
| G1 | Pin every version: Modal SDK, vLLM, model revision, GPU type | Stage 3 compares start times; a silent version change would ruin the comparison |
| G2 | Cost calculator using Modal's **live** prices: GPU, CPU, RAM and storage, including idle time before shutdown | Without the idle time and the CPU/RAM, costs come out about 40% low. On an A10 with 4 cores and 32 GiB, the GPU is $0.99/h of the $1.44/h total. |
| G3 | Spend guard: refuse a run whose estimate breaks the per-run cap ($3) or the Phase 1 total ($25) | Credits can't be spent by accident |
| G4 | Spend ledger plus Modal's own bill for the project, so estimate and reality can be compared | Lets the final brief state measured cost, not guesses |
| G5 | Qwen3-8B on a Modal Volume, complete and readable with internet access turned off | Stage 2 measures start-up phases; downloading must not be one of them |
| G6 | Replace the template's placeholder code (a fake model client and `diagnostics` command) with this project's real modules | Template placeholders would be dead code and dead tests |

**Not in Stage 1:** no GPU, no vLLM process, no endpoint. Those are Stage 2.

## How it works

### What a Modal App, Function and Volume are, in this stage

```
local machine ── make weights ──► Modal App "vllm-bench-weights"
                                   └─ Function download()   (CPU only, no GPU)
                                         └─ writes to Volume "vllm-bench-hf"
                                              (network disk that survives after the container stops)
```

- **App:** a named group of functions that is deployed or run together.
- **Function:** code that runs in a container Modal starts on demand and stops afterwards. Billing is per second of run time.
- **Volume:** a disk that outlives containers. In Stage 2, the GPU container mounts it and reads the weights from it. Modal quotes up to 2.5 GB/s, so the 16 GB should load in seconds rather than minutes.

### Components

| File (new unless noted) | What it does |
|---|---|
| `src/modal_vllm_concurrency/pins.py` | One place for every fixed choice: model `Qwen/Qwen3-8B` at revision `b968826d…`, GPU `A10`, vLLM `0.35.0`, Volume and App names, project tag, budget caps |
| `configs/rates.json` | Snapshot of Modal's live prices from `modal billing rates --json`, committed so the reason a cost estimate changed is visible in git. `make rates` refreshes it. |
| `src/modal_vllm_concurrency/cost.py` | Pure arithmetic: resources × seconds × rates. Seconds include idle time before shutdown (`scaledown_window`) for each container. No file or network access, so it is easy to test. |
| `src/modal_vllm_concurrency/spend.py` | The guard and the ledger. Checks a run's estimate against both caps and appends a line to `results/spend_ledger.jsonl`. Fetches Modal's actual bill for apps tagged `project=vllm-bench`. |
| `src/modal_vllm_concurrency/weights.py` | The Modal App. `download()` fetches the pinned revision into the Volume and skips files already there, so re-running is safe. `verify()` opens the Volume in a fresh container with Hugging Face downloads switched off (`HF_HUB_OFFLINE=1`), and checks every file is present at the size Hugging Face reports. |
| `src/modal_vllm_concurrency/cli.py` (rewritten) | `cost` prints rates and stage estimates; `spend` prints the ledger next to Modal's bill. Replaces `diagnostics`. |
| `Makefile` (edited) | New targets below; the template's quality targets are kept |
| `AGENTS.md` (edited) | Swaps the template's generic "provider-neutral model client" rule for spend rules: estimate before any run, tag every app, stop everything at the end of a session |
| Removed | Template placeholders `models.py`, `testing.py`, `diagnostics.py`, `config.py`, `configs/default.toml` and their tests. `evals/README.md` is removed too: it is guidance for testing chatbot answers, which this project doesn't do. |

**Labels:** every Modal app the project creates carries `tags={"project": "vllm-bench", "stage": "1"}`. Modal's billing report can filter by tag, so the ledger compares to the bill for exactly this project.

### New `make` targets

| Target | Does | Spend |
|---|---|---|
| `make setup` | Install locked deps, install hooks, confirm Modal login | none |
| `make rates` | Refresh `configs/rates.json` from Modal | none |
| `make cost` | Print the rate table and the estimated cost of each Stage 1–5 run | none |
| `make weights` | Estimate → guard → download → ledger line | ~$0.02 + storage |
| `make weights-verify` | Offline readability and size check on the Volume | < $0.01 |
| `make spend` | Ledger total next to Modal's billed cost for the project tag | none |
| `make ps` / `make stop` | List running project apps / stop them all and confirm none remain | none |

### Cost of this stage

- **Download:** one CPU container (2 cores, 4 GiB) for about 5 min, roughly $0.01.
- **Verify:** about 1 min, roughly $0.002.
- **Storage:** 16.4 GB on a Volume is about $1.38 per month, charged until we delete it. It goes on the ledger as a standing cost, and Stage 5 lists the Volume in teardown with a choice to keep it for Phase 2.
- **Stage total:** well under $0.10 of the $25 Phase 1 cap.

### Tooling rule: everything through uv

- The project pins `modal==1.7.0` as a dependency. Every Modal command runs as `uv run modal …` inside `make`, never the global pipx CLI (1.5.4).
- Tests, lint and scripts also go through `uv run`, as the template already does.
- `make setup` fails if the Modal version in the project is not 1.7.0.

## Delivery: five small PRs, merged in order

`main` holds only the original template (pushed, CI green). Each PR below is its own branch off the latest `main`, passes `make check-all` and CI, and merges before the next one starts.

| # | Branch | Contains | Spends |
|---|---|---|---|
| 1 | `docs/project-plan` | `docs/plan.md` (top-level plan), `docs/stages/stage-1.md` (this plan). `AGENTS.md`: spend rules, uv-only, branch-and-PR rule. | no |
| 2 | `chore/project-skeleton` | Add `modal==1.7.0` and `pins.py`. Remove template placeholders and their tests. CLI skeleton. Make targets `setup`, `ps`, `stop`. | no |
| 3 | `feat/cost-model` | `configs/rates.json`, `cost.py`, `make rates`, `make cost`, tests | no |
| 4 | `feat/spend-guard` | `spend.py` (caps, ledger, Modal bill by tag), `make spend`, tests | no |
| 5 | `feat/model-weights` | `weights.py` (download + verify on the Volume), `make weights`, `make weights-verify`, tests; then the live run, with its ledger lines and Volume contents recorded in the PR description | ~$0.02 |

PRs 1–4 cost nothing and can be reviewed offline. Only PR 5 touches Modal.

## Definition of Done

Stage 1 is done when **all** of these are true:

1. `make check-all` passes: formatting, lint, strict type checks, unit tests, build, integration tests.
2. `make cost` prints, from the committed snapshot, an A10 + 4 cores + 32 GiB rate of **$1.4352/h**, plus an estimate per later run.
3. `make weights` finishes. A second run is a no-op that reports every file already present.
4. `make weights-verify` passes in a container with Hugging Face downloads switched off (`HF_HUB_OFFLINE=1`): all 5 weight shards plus the config and tokenizer files are present at the exact sizes Hugging Face lists (16.4 GB total).
5. The files live on the Volume, not in one container: `make weights-verify` reads them from a fresh container that did not download them.
6. The ledger has an entry for each Stage 1 run. `make spend` shows Modal's billed amount for the project tag, within $0.05 of the ledger (allowing for billing delay).
7. `make ps` shows nothing running.
8. All five PRs merged into `main` through GitHub, each with green CI. No direct pushes to `main`.

## Test plan

### Unit tests (offline, run on every commit)

| Area | Test | Expected |
|---|---|---|
| Cost | One hour active: A10 + 4 cores + 32 GiB at fixture rates | $0.99 + $0.1892 + $0.256 = **$1.4352** |
| Cost | Same run with 3 containers and `scaledown_window=60` | Adds 3 × 60 s of idle time = **$0.0718** |
| Cost | Zero seconds / negative seconds | $0.00 / rejected with an error |
| Cost | GPU type missing from the rate table | Rejected, naming the missing type. A GPU must never silently cost $0. |
| Cost | Storage: 15.3 GiB for one month | **$1.377** |
| Guard | Estimate $3.50 vs $3 per-run cap | Refused |
| Guard | Ledger total $24, new estimate $1.50, $25 cap | Refused |
| Guard | Ledger total $10, new estimate $0.50 | Allowed |
| Ledger | Append two entries in a temp folder, read back | Same entries, correct total. A corrupt line is reported, not skipped. |
| Rates | Load the real `configs/rates.json` | Has A10, CPU, RAM and storage keys, all positive |
| Weights | Compare an expected file list to what is present: missing file / wrong size / complete | Names the missing file / names the size mismatch / passes |

### Integration tests (offline, run before each push)

- `modal-vllm-concurrency cost` runs as an installed CLI and prints the $1.4352/h line.

### Live checks (cost money, run only by `make` targets, never by pytest)

| Check | How | Expected |
|---|---|---|
| Login works | `make setup` | Active Modal profile shown; app list succeeds |
| Download skips existing files | Run `make weights` twice | Second run writes 0 bytes and takes seconds |
| Weights readable without internet | `make weights-verify`, with `HF_HUB_OFFLINE=1` | Passes; any missing file fails loudly |
| Estimate matches bill | `make spend` the next hour | Within $0.05 |
| Clean teardown | `make ps` | Nothing running |

## Things that could go wrong

| Risk | Plan |
|---|---|
| Strict type checking fails on `huggingface_hub`, which only exists inside the container | Exempt that one import in the type-check settings rather than install it locally |
| Modal's prices change between snapshot and bill | `make rates` refreshes the snapshot; the ledger records which snapshot each estimate used |
| Pricing page says "A10"; the billing API says "a10g" | Map both names to one rate and add the mismatch to the product-observation candidates |
| Billing data arrives up to an hour late | Comparing the ledger to the bill is a soft check in Stage 1 and a hard one in Stage 5 |
| Slow download from Hugging Face | Fast-transfer setting on, 20-min timeout, re-run resumes |

## Facts checked while planning (12 Dec 2026)

- **Modal SDK:** CLI installed is 1.5.4, PyPI latest is 1.7.0. Since 1.5.4 there are no changes to Servers or autoscaling. 1.7.0 needs Python 3.11 or later; the template uses 3.12.
- **Workspace:** image builder version `2025.06`, which 1.7.0 still supports. Environment is `main`; no apps or volumes yet.
- **Live rates:** A10G $0.99/h, CPU $0.0473 per core-hour, RAM $0.008 per GiB-hour, Volume storage $0.09 per GiB-month.
- **Volumes:** Modal recommends `version=2` for new Volumes.
- **Billing:** reports can filter by App tags and output JSON.
- **Model:** `Qwen/Qwen3-8B` is ungated and Apache-2.0, 5 shards, 16.4 GB.

## After Stage 1

Review the cost table (and anything surprising in it), the ledger against the bill, and the Volume contents. Then write the Stage 2 plan.
