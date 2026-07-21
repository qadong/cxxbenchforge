# CxxBenchForge Artifact

This directory is for the CxxBenchForge paper experiments. 

## Layout

- `BEATA/`: behavior-aware test augmentation code. This includes semantic
  mutation generation, original-suite mutation scanning, behavior-gap
  strengthening, augmented-suite manifest construction, and the LLM-based test
  verifier for implementation-coupled tests.
- `DockerCrafter/`: Docker build-environment construction code and data. This
  includes Dockerfile generation/repair, build option and dependency context
  extraction, batch runners, 232 build-success data, and ablation samples.
- `harness/`: SWE-bench-style patch evaluation harnesses for original tests and
  BEATA-strengthened tests, plus diagnostic metric scripts.
- `data/benchmark/`: benchmark JSONL files. `cxxbenchforge_232.jsonl` is the
  main 232-instance dataset used for the paper tables.
- `data/predictions/`: merged 232-benchmark agent/model patch predictions used
  in the experiments.
- `data/augmented_suites/`: exported augmented test suites with patch paths
  rewritten for this artifact. `aug_suite_manifest_232_behavioral_only.jsonl`
  keeps the suites accepted by the LLM-based test verifier.
- `data/results/`: compact final CSV/JSON summaries for repair, localization,
  difficulty, repository categories, and augmentation impact, organized by the
  paper RQ order.
- `DockerCrafter/data/results/`: DockerCrafter-specific final summaries,
  including the validated instance retention ablation table and per-instance
  retained/failed manifests for the ablation configurations.
- `data/plots/`: selected plot data and final plot assets.

Large intermediate debugging artifacts, raw long-running logs, temporary Docker
outputs, and per-instance rerun directories are intentionally excluded.

## Environment

Install Python dependencies from the artifact root:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Docker is required for patch evaluation and augmentation because benchmark
instances are evaluated inside reproduced repository images.

For LLM-dependent BEATA stages, create `.env` from `.env.example` and set either
`OPENAI_API_KEY` or `DEEPSEEK_API_KEY`.

## Common Commands

Run original project tests for a prediction file:

```bash
cd harness
../.venv/bin/python scripts/run_normal_tests.py \
  --input ../data/benchmark/cxxbenchforge_232.jsonl \
  --patches ../data/predictions/model_patches/openhands_gpt5_patch.jsonl \
  --out-dir ../runs/eval_normal_openhands_gpt5_232 \
  --jobs 4 \
  --timeout 7200 \
  --docker-network host \
  --use-fix-run
```

Run BEATA-strengthened tests using verifier-accepted augmented suites:

```bash
cd harness
../.venv/bin/python scripts/run_augmented_tests.py \
  --input ../data/benchmark/cxxbenchforge_232.jsonl \
  --patches ../data/predictions/model_patches/openhands_gpt5_patch.jsonl \
  --suite-manifest ../data/augmented_suites/aug_suite_manifest_232_behavioral_only.jsonl \
  --out-dir ../runs/eval_augmented_openhands_gpt5_232 \
  --jobs 4 \
  --timeout 7200 \
  --docker-network host \
  --use-fix-run
```

Run the LLM-based test verifier on exported suites:

```bash
cd BEATA
../.venv/bin/python scripts/judge_augmented_test_coupling.py \
  --input ../data/benchmark/cxxbenchforge_232.jsonl \
  --suite-manifest ../data/augmented_suites/aug_suite_manifest_232_all.jsonl \
  --out ../runs/coupling_judge.jsonl \
  --summary-out ../runs/coupling_judge.summary.json \
  --skip-missing-dataset \
  --temperature 0
```

## Included Final Result Summaries

- `data/results/rq1_repair_performance/repair_pass_rates_232.csv`
- `data/results/rq1_repair_performance/apply_compile_pass_summary_232.csv`
- `data/results/rq1_repair_performance/location_metrics_232/location_metrics_summary.csv`
- `data/results/rq2_generalization/repo_category_generalization_232.csv`
- `data/results/rq2_generalization/difficulty_generalization_232.csv`
- `data/results/rq3_augmented_oracle/rq3_agent_impact_232.csv`
- `data/results/rq3_augmented_oracle/rq3_pattern_contribution.csv`
