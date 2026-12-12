# Modal vLLM Concurrency

Modal request-count autoscaling vs vLLM KV-cache capacity under bursty mixed-length traffic.

Profile: `python-core` · License: `MIT`

See [`docs/plan.md`](docs/plan.md) for what the project measures and why, and
[`docs/stages/`](docs/stages/) for each stage's detailed plan.


## Start locally

```bash
git init -b main
make sync
make hooks
make check-all
```

Run `make setup` once (it also checks the Modal login). `make ps` lists this project's
running Modal apps; `make stop` stops them and confirms none remain.


## Quality commands

`make sync`, `lock`, `hooks`, `format`, `format-check`, `lint`, `typecheck`, `test`,
`build`, `check`, and `check-all` are stable project interfaces. `make check` runs every
pre-commit hook over tracked files and always runs formatting checks, linting, typechecks,
and unit tests. The installed pre-push hook runs `make check-all`, adding builds and
integration checks.

## Create the GitHub repository

Run `make check-all` before the initial push. This is the one permitted direct push to
`main`, used only to bootstrap a brand-new, empty remote:

```bash
git add .
git commit -m "Create initial project scaffold"

gh repo create kwokchunghim/modal-vllm-concurrency \
  --private \
  --source=. \
  --remote=origin

git push -u origin main
gh run watch
make github-protect
```

Use `--public` instead of `--private` for a public repository. For an existing remote:

```bash
git remote add origin git@github.com:<owner>/<repository>.git
git push -u origin main
```

Wait for the first successful CI run before requiring its status check. Preview the
idempotent branch-protection payload without changing GitHub:

```bash
make github-protect DRY_RUN=1
```

## Branch workflow

Preserve or resolve worktree changes, then:

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/short-description
gh pr create --draft
```

Use a `feat/`, `fix/`, `docs/`, or `chore/` branch and focused commits. After the
one-time empty-repository bootstrap, never push directly to `main`, force-push, or
rewrite published history. Merge current `origin/main` into a published feature branch
rather than rebasing it.

This repository is an independent snapshot. It will not automatically receive later
changes from the Cookiecutter template.
