# DockerCrafter

DockerCrafter is the CxxBenchForge module for reproducing C/C++ repository
build environments. It generates Dockerfiles, repairs build failures with LLM
feedback, extracts build options/dependency context, and optionally runs
in-container debugging when verification fails.

## Layout

- `src/`: core DockerCrafter implementation.
- `scripts/`: JSONL runners, batch orchestration, image publishing helpers, and
  statistics scripts used for the paper artifact.
- `data/benchmark/build_success_232.jsonl`: authoritative 232-instance
  DockerCrafter build-success file used by CxxBenchForge.
- `data/tasks/tasks_232.jsonl`: runner-compatible 232 task file derived from
  `build_success_232.jsonl`.
- `data/ablation/`: fixed 50/100-instance build-success samples used for
  DockerCrafter ablations.
- `data/results/ablation_retention_100.*`: DockerCrafter ablation retention
  summary. The reported validated instance retention rates are 100.00% for the
  full pipeline, 91.00% without the Compile Options Graph, 60.00% without the
  debugger, and 48.00% without both.
- `data/results/ablation_instances/`: per-instance retained/failed manifests
  for the full configuration and the three ablation configurations. Each row
  includes the instance status and, when available, the `raw_result_path` used
  to trace the retained or failed outcome.

Generated Docker workspaces, build logs, pipeline result directories, local
repository checkouts, `.env`, Python caches, and egg-info metadata are excluded
from this artifact directory.

## Setup

From this directory:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
cp .env.example .env
```

Set the LLM provider keys and Docker/image settings in `.env`. Docker must be
available locally for build and verification runs.

## How to Run DockerCrafter

DockerCrafter consumes a JSONL task file. Each task must provide at least
`instance_id`, `repo`, `base_commit`, `problem_statement`, `patch`, and
`test_patch`. The released 232-task file is already normalized at
`data/tasks/tasks_232.jsonl`.

The artifact does not include local repository checkouts. On a fresh machine,
pass `--clone-if-missing`; DockerCrafter will clone the target GitHub repository
under `--repo-root` and check out the task base commit.

### Run One Task

Run one 232 task by JSONL index:

```bash
python scripts/run_task_from_jsonl.py \
  --tasks-file data/tasks/tasks_232.jsonl \
  --index 0 \
  --repo-root repos \
  --clone-if-missing
```

Important outputs:

- generated Docker/build artifacts: `dockerfile_playground/<instance_id>/`
- pipeline result JSON: `pipeline_results/<instance_id>.json`
- success summary rows: `batch_runs/build_success.jsonl`
- logs: `logs/`

### Run a Batch

Run all 232 tasks with isolated checkouts:

```bash
python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/tasks/tasks_232.jsonl \
  --repo-root repos \
  --clone-if-missing \
  --output-dir batch_runs/dockercrafter_232 \
  --summary-file batch_runs/dockercrafter_232/summary.jsonl \
  --concurrency 4 \
  --isolate-repos
```

Run only a slice or selected task indices:

```bash
python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/tasks/tasks_232.jsonl \
  --start 0 \
  --end 10 \
  --repo-root repos \
  --clone-if-missing \
  --concurrency 2 \
  --isolate-repos

python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/tasks/tasks_232.jsonl \
  --indices 0 7 42 \
  --repo-root repos \
  --clone-if-missing \
  --concurrency 2 \
  --isolate-repos
```

### Reuse an Existing Image

If a Docker image was already generated and only verification should be rerun:

```bash
python scripts/run_task_from_jsonl.py \
  --tasks-file data/tasks/tasks_232.jsonl \
  --index 0 \
  --repo-root repos \
  --start-from verify \
  --image-tag <existing-image-tag>
```

If `--image-tag` is omitted, the runner tries to infer it from the existing
`pipeline_results/<instance_id>.json`.

### Run Ablations

Disable the Compile Options Graph:

```bash
python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/ablation/build_success_ablation_100.jsonl \
  --disable-cog \
  --experiment-name no_cog \
  --repo-root repos \
  --clone-if-missing \
  --concurrency 4 \
  --isolate-repos
```

Disable the in-container debugger:

```bash
python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/ablation/build_success_ablation_100.jsonl \
  --disable-in-container-debugger \
  --experiment-name no_debug \
  --repo-root repos \
  --clone-if-missing \
  --concurrency 4 \
  --isolate-repos
```

Disable both:

```bash
python scripts/batch_run_tasks_jsonl.py \
  --tasks-file data/ablation/build_success_ablation_100.jsonl \
  --disable-cog \
  --disable-in-container-debugger \
  --experiment-name no_cog_no_debug \
  --repo-root repos \
  --clone-if-missing \
  --concurrency 4 \
  --isolate-repos
```

With `--experiment-name`, outputs are isolated under
`dockerfile_playground/ablation/<experiment>/`,
`pipeline_results/ablation/<experiment>/`,
`batch_runs/ablation/<experiment>/`, and `logs/ablation/<experiment>/`.

## Utility Commands

Summarize the released 232 build-success data:

```bash
python scripts/stat_build_success.py data/benchmark/build_success_232.jsonl
```

Use the released ablation retention summary:

```bash
cat data/results/ablation_retention_100.csv
```

Inspect retained and failed instances for one ablation:

```bash
wc -l data/results/ablation_instances/no_debug_success.jsonl \
  data/results/ablation_instances/no_debug_failed.jsonl
```
