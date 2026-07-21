# Data

Important files:

- `benchmark/cxxbenchforge_232.jsonl`: main 232-instance dataset.
- `predictions/model_patches/`: merged 232-benchmark patch predictions from
  repair frameworks and models.
- `augmented_suites/aug_suite_manifest_232_all.jsonl`: 167 augmented suites
  applicable to the 232-instance dataset.
- `augmented_suites/aug_suite_manifest_232_behavioral_only.jsonl`: 161 suites
  accepted as behavioral by the LLM-based test verifier.
- `augmented_suites/coupling_judge_v4.jsonl`: per-suite verifier judgements.
- `results/rq1_repair_performance/`: baseline repair, apply/compile, and
  localization summaries.
- `results/rq2_generalization/`: repository-category and difficulty summaries.
- `results/rq3_augmented_oracle/`: BEATA-strengthened oracle impact summaries.
