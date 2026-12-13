.DEFAULT_GOAL := help
PROFILE := python-core
PRE_COMMIT := uvx --from pre-commit==4.3.0 pre-commit
.PHONY: help sync lock hooks format format-check lint typecheck test build quality-all check check-all test-integration github-protect setup pins ps stop rates cost spend manifest weights weights-verify proxy-token deploy ask runs probe smoke

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install exact dependencies from uv.lock
	uv sync --frozen

lock: ## Refresh uv.lock
	uv lock

hooks: ## Install pre-commit and pre-push hooks
	@test -d .git || (echo "Run git init -b main first" >&2; exit 1)
	$(PRE_COMMIT) install --hook-type pre-commit --hook-type pre-push

format: ## Format Python and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

format-check: ## Check Python formatting without changing files
	uv run ruff format --check .

lint: ## Lint Python
	uv run ruff check .

typecheck: ## Run strict static type checking
	uv run mypy src tests

test: ## Run unit tests
	uv run pytest tests --ignore=tests/integration

build: ## Build wheel and source distribution
	uv build

setup: sync hooks pins ## Install deps and hooks, check pins and Modal login
	uv run modal profile current
	uv run modal app list > /dev/null

pins: ## Print pinned versions; fail if the installed modal differs
	uv run modal-vllm-concurrency pins

ps: ## List this project's active Modal apps
	uv run modal-vllm-concurrency ps

stop: ## Stop every project Modal app and confirm none remain
	uv run modal-vllm-concurrency stop

rates: ## Refresh configs/rates.json from Modal's live prices
	uv run modal-vllm-concurrency rates

cost: ## Print rates and Phase 1 cost estimates from configs/rates.json
	uv run modal-vllm-concurrency cost

spend: ## Print the spend ledger next to Modal's billed cost for this project
	uv run modal-vllm-concurrency spend

manifest: ## Refresh configs/model_manifest.json from Hugging Face
	uv run modal-vllm-concurrency manifest

weights: ## Budget-check, then copy the pinned model into the Modal Volume (CPU only)
	uv run modal-vllm-concurrency approve weights-download
	uv run modal run -m modal_vllm_concurrency.weights::download_main

weights-verify: ## Budget-check, then check the Volume's model files with Hugging Face downloads off
	uv run modal-vllm-concurrency approve weights-verify
	uv run modal run -m modal_vllm_concurrency.weights::verify_main

proxy-token: ## Create the Servers' proxy token once (.env); allow it in the deploy environment
	uv run modal-vllm-concurrency proxy-token

deploy: ## Deploy the vLLM Server (no container runs, and nothing is billed, until a request)
	uv run modal deploy -m modal_vllm_concurrency.server

ask: ## Budget-check, wait for the Server (may start an A10), then send one prompt
	uv run modal-vllm-concurrency approve boot
	uv run modal-vllm-concurrency ask

runs: ## Copy the Server containers' records into results/runs/; print start-up and counters
	uv run modal-vllm-concurrency runs

N ?= 4
probe: ## Budget-check, then N streams at once per round (N=4, N="1 4 16"); may start an A10
	uv run modal-vllm-concurrency probe --n $(N)

smoke: ## Budget-check, deploy, run the Stage 2 acceptance test end to end, then stop the app
	uv run modal-vllm-concurrency approve smoke
	uv run modal deploy -m modal_vllm_concurrency.server
	uv run modal-vllm-concurrency smoke; status=$$?; uv run modal-vllm-concurrency stop || status=1; exit $$status

test-integration: ## Run CLI integration tests
	uv run pytest tests/integration

quality-all: format-check lint typecheck test ## Always-run pre-commit quality gate

check: ## Run every pre-commit hook over the repository
	$(PRE_COMMIT) run --all-files --hook-stage manual

check-all: check build test-integration ## Add builds and integration tests

github-protect: ## Apply main protection; set DRY_RUN=1 to print only
	python3 scripts/github_protect.py $(if $(filter 1 true yes,$(DRY_RUN)),--dry-run,)
