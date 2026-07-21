#!/usr/bin/env bash
# Optional: set DIFFERENTIAL_TEST_CMD and run Python differential_eval from repo root.
# Example: DIFFERENTIAL_TEST_CMD='ctest -R MyTest --output-on-failure' python -m ...

set -euo pipefail
echo "Use DIFFERENTIAL_TEST_CMD with src.differential_eval.run_differential_evaluation from Python,"
echo "or run two clones manually (G track vs P track) per docs/DATASET.md."
