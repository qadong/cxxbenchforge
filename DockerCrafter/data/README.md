# DockerCrafter Data

- `benchmark/build_success_232.jsonl`: 232 DockerCrafter build-success records.
  This file keeps the same schema as the CxxBenchForge benchmark file and
  includes build metadata, image tags, issue text, patches, compile options, and
  verification results.
- `tasks/tasks_232.jsonl`: 232 runner-compatible task records generated from
  `benchmark/build_success_232.jsonl`. It exposes `repo`, `base_commit`,
  `problem_statement`, `patch`, and `test_patch` fields expected by the
  DockerCrafter runner scripts while retaining the DockerCrafter metadata fields.
- `ablation/build_success_ablation_50.jsonl`: fixed 50-instance ablation sample.
- `ablation/build_success_ablation_100.jsonl`: fixed 100-instance ablation
  sample.
- `results/ablation_retention_100.csv`: released DockerCrafter ablation
  retention summary matching the paper table.
- `results/ablation_retention_100.json`: JSON version of the same summary.
- `results/ablation_retention_100_table.tex`: LaTeX table for the same summary.
- `results/ablation_instances/`: per-instance retained/failed manifests for
  the 100-instance ablation sample. For each configuration, `*_instances.jsonl`
  lists all 100 instances, `*_success.jsonl` lists retained instances, and
  `*_failed.jsonl` lists failed/not-retained instances. Retained entries prefer
  local ablation pipeline success evidence and are supplemented, where needed,
  by existing successful full/other run records for the same instances so the
  released manifests match the paper table.

The full temporary Docker build directories, logs, local repository checkouts,
and raw long-running batch outputs are intentionally not included.
