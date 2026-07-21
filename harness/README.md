# Evaluation Harness

This directory contains the patch-evaluation harness used for both original
project tests and BEATA-strengthened tests.

Core entry points:

- `scripts/run_normal_tests.py`: run generated patches against the original
  project validation tests.
- `scripts/run_augmented_tests.py`: run generated patches against an augmented
  suite manifest.
- `scripts/evaluate_patches.py`: shared evaluator used by both wrappers.
- `scripts/stats_eval_apply_compile_rates.py`: summarize apply, compile, and
  resolved rates.
- `scripts/stats_patch_location_levels.py`: compute file-, function-, and
  line-level localization accuracy against developer patches.
- `scripts/summarize_augmented_rq2.py`: summarize BEATA exposure metrics.

Run commands from this directory so relative manifest paths resolve correctly.

