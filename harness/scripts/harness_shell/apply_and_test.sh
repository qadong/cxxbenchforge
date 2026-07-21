#!/usr/bin/env bash
# Repro harness: checkout base, apply T0 -> G -> extra_test.patch, then run tests.
# Configure via environment variables (no hardcoded paths).

set -euo pipefail

: "${REPO_URL:?Set REPO_URL (git clone URL or file:///path/to/repo)}"
: "${BASE_COMMIT:?Set BASE_COMMIT}"
: "${TEST_PATCH_FILE:?Path to test.patch (T0)}"
: "${GOLDEN_PATCH_FILE:?Path to golden fix.patch (G)}"
: "${EXTRA_TEST_PATCH_FILE:?Path to extra_test.patch (T*)}"
: "${TEST_CMD:?Shell command to build and test from repo root, e.g. ./build_and_test.sh}"

WORKDIR="${WORKDIR:-$(mktemp -d /tmp/brata_harness_XXXXXX)}"
echo "Using workdir: $WORKDIR"

git clone "$REPO_URL" "$WORKDIR/repo"
cd "$WORKDIR/repo"
git checkout -f "$BASE_COMMIT"
git apply --ignore-space-change --ignore-whitespace "$TEST_PATCH_FILE"
git apply --ignore-space-change --ignore-whitespace "$GOLDEN_PATCH_FILE"
git apply --ignore-space-change --ignore-whitespace "$EXTRA_TEST_PATCH_FILE"

eval "$TEST_CMD"
