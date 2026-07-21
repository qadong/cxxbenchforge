# BEATA

BEATA contains the behavior-aware test augmentation pipeline.

Core entry points:

- `scripts/full_behavior_mutation_pipeline.py`: end-to-end mutation generation,
  original-suite scan, and behavior-gap strengthening.
- `scripts/original_suite_mutation_pipeline.py`: original-suite mutation
  generation and scan.
- `scripts/generate_semantic_mutations.py`: LLM semantic-near mutation
  generation.
- `scripts/original_suite_mutation_scan.py`: scan candidate mutants/patches
  against the original project oracle.
- `scripts/behavior_gap_strengthening.py`: synthesize augmented tests for
  survived mutants.
- `scripts/build_aug_suite_manifest.py`: build augmented-suite manifests from
  strengthening outputs.
- `scripts/judge_augmented_test_coupling.py`: LLM-based test verifier for
  implementation-coupled augmented tests.
- `scripts/filter_augmented_suite_manifest_by_judge.py`: filter manifests using
  verifier judgements.

The main reusable modules live in `src/pbt_agent/`.

