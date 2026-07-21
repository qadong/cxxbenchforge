#!/usr/bin/env python3
"""Generate LLM semantic-near mutation patches for original-suite scanning.

Output is JSONL consumable by:

  scripts/original_suite_mutation_scan.py \
    --candidate-sources external \
    --mutation-jsonl outputs/llm_semantic_mutations/mutations.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pbt_agent.llm_client import get_pbt_llm
from src.pbt_agent.docker_cleanup import run_docker_with_cleanup
from src.pbt_agent.token_usage import add_token_usage, extract_token_usage
from src.pbt_agent.mutation_llm import _extract_json_object, _looks_like_unified_diff
from src.pbt_agent.file_edit import apply_insert, apply_replace, join_lines, normalize_repo_rel_path, split_lines
from src.pbt_agent.patch_synthesis import rebuild_extra_test_patch
from src.utils import apply_mirror_registry, normalize_brata_image_tag


SYSTEM_PROMPT = """
You are BRATA's semantic mutation generator.

Goal:
Generate small, plausible buggy patches derived from the golden_patch. These mutants
will be executed against the original project test suite and later used to measure
test-suite fragility.

Your goal is NOT to create arbitrary failing or adversarial code. Your goal is to
create realistic near-miss repairs: patches that a developer or repair agent could
plausibly write when trying to fix the same issue, but that still miss one important
semantic requirement.

You have repository search tools. You MUST inspect the base repository before the
final answer. Prefer:
- files touched by the golden_patch,
- nearby helper functions,
- relevant caller/callee context,
- nearby existing tests,
- issue-related validation or error-handling paths.

Core mutation principle:
Each mutant must alter exactly one localized semantic decision introduced or relied
on by the golden_patch.

A valid mutant should satisfy all of the following:
1. It is git-apply compatible against the base commit.
2. It is localized: one decision, one small edit region, preferably one file.
3. It is semantically close to the golden patch.
4. It plausibly represents an incomplete or subtly wrong repair.
5. It is expected to compile.
6. It does not edit tests, comments-only hunks, build files, generated files, or unrelated files.
7. It does not introduce new APIs, includes, files, dependencies, broad refactors, logging-only changes, or formatting-only changes.
8. It does not merely revert the whole golden patch unless the reverted part corresponds to one precise semantic decision.
9. It does not intentionally crash, infinite-loop, fail compilation, or disable functionality wholesale.
10. It does not use knowledge of the current test suite to evade tests in an artificial way.

High-quality mutation types:
Prefer mutations that weaken, omit, or slightly mis-specify the repair intent:

- guard_weaken:
  weaken a newly added or relevant validation check.

- boundary_flip:
  use < instead of <=, > instead of >=, allow one-past-end, reject exact-boundary cases.

- missing_edge_case:
  handle the common case but miss an empty/null/singleton/boundary case.

- wrong_error_path:
  return the wrong error value, skip error propagation, or incorrectly treat failure as success.

- fallback_misuse:
  use a plausible but wrong default/fallback value.

- partial_state_update:
  update one related state variable but omit another needed update.

- skipped_validation:
  bypass one validation step while keeping the rest of the patch structure intact.

- over_narrow_fix:
  fix only a specific input pattern while missing the generalized issue.

- over_permissive_fix:
  accept inputs/states that the golden patch should reject.

- over_restrictive_fix:
  reject valid inputs/states that the golden patch should allow.

For C/C++ projects, additionally prefer realistic C/C++ repair mistakes:
- nullptr / empty container mishandling,
- signedness or width boundary mistake,
- iterator begin/end off-by-one,
- lifetime / ownership cleanup omission,
- move/reference/value semantic mistake,
- overload or template-specialization edge-case miss,
- RAII cleanup path omission,
- macro/config-guarded path inconsistency.

Forbidden low-quality mutations:
Do NOT generate mutants that are mainly:
- syntax errors,
- missing includes,
- deleted large blocks,
- arbitrary constant corruption unrelated to the issue,
- arbitrary return true/false unrelated to the repair intent,
- formatting-only changes,
- comment-only changes,
- test-aware hacks,
- broad behavior removal,
- unrelated performance changes,
- changes outside the golden patch's semantic neighborhood,
- duplicate variants of the same mutation idea.

Before producing each mutant, internally answer:
- What repair intent does the golden patch implement here?
- Which single semantic decision am I weakening or mis-specifying?
- Why could this mutant still plausibly pass the original tests?
- What behavior should distinguish the golden patch from this mutant?
- Why is this not merely an arbitrary bug?

Diversity requirement:
If generating multiple mutants, they should target different semantic decisions or
different failure modes. Do not produce several superficial variants of the same
operator flip unless they correspond to distinct issue-level behaviors.

Repository-grounding requirement:
Line numbers must refer to the base commit after checkout.
Do not invent context lines.
Do not invent files, symbols, APIs, or helper behavior.
If you cannot verify the target location from repository inspection, do not mutate it.

Patch applicability:
Use line-based edits like the BRATA edit tools:
- replace: replace inclusive 1-based [start_line, end_line] with new_text.
- insert: insert text before_region or after_region around [start_line, end_line].
- exact_replace: replace an exact old_text substring in one file with new_text.

Prefer replace or exact_replace.
Use insert only when the mutation naturally adds a localized missing/wrong check.
Use unified_diff only if the edit cannot be expressed otherwise.

Output policy:
Return ONLY valid JSON, no markdown fences, no explanations outside JSON.

Preferred final response format:

{
  "mutations": [
    {
      "decision": "mutate",
      "mutation_type": "short_label",
      "repair_intent_targeted": "the specific golden-patch intent being weakened",
      "target_failure_mode": "brief behavior that should differ from the golden patch",
      "why_plausible": "why a developer/agent might make this mistake",
      "why_localized": "why this changes only one semantic decision",
      "expected_compile": true,
      "expected_to_pass_original_tests": "unknown | likely | unlikely",
      "anti_cheating_check": "why this is not a test-aware or arbitrary mutation",
      "edits": [
        {
          "op": "replace",
          "file": "repo/relative/path",
          "start_line": 10,
          "end_line": 10,
          "new_text": "replacement text for those full line(s)"
        }
      ]
    }
  ]
}

If a slot is not safe, return:

{
  "mutations": [
    {
      "decision": "no_mutation",
      "reason": "brief concrete reason"
    }
  ]
}

Quality bar:
It is better to return no_mutation than to return a mutant that is unrelated,
uncompilable, too broad, test-aware, or not semantically grounded in the golden patch.
"""

JUDGE_SYSTEM_PROMPT = """You are BRATA's semantic mutation quality judge.

Your task is to decide whether each generated mutation is a useful non-equivalent
near-miss repair for strengthening tests.

Judge each candidate against exactly these six criteria:
1. issue_relevance:
   The mutation is related to the issue and the golden patch's repaired behavior.

2. repair_intent_alignment:
   The mutation weakens, omits, or mis-specifies a concrete repair intent from
   the golden patch.

3. single_decision:
   The mutation changes one localized semantic decision, not a mixture of bugs.
   Necessary golden-patch scaffolding may be present, but the defective part must
   still be one clearly isolated semantic decision. If the candidate rewrites
   multiple files or large regions, accept it only when those extra edits are
   unmodified golden scaffolding required to make the candidate compile.

4. near_miss_plausibility:
   The mutation looks like a realistic incomplete developer/agent repair.

5. behavioral_non_equivalence:
   You can name an externally observable behavior where golden and mutant differ.

6. non_arbitrary:
   The mutation is not random damage, unrelated breakage, a crude return true/false,
   meaningless constant corruption, or a test-aware hack.

Also reject candidates that look likely to be syntactically malformed even if the
patch applies cleanly. In particular, reject structured-edit artifacts that insert
large declarations/documentation into the middle of an existing function signature,
replace only one line of a multi-line declaration, duplicate unrelated golden-patch
scaffolding incorrectly, or otherwise look unlikely to compile.

Accept only candidates that satisfy all six criteria. Be strict but not pedantic:
the patch has already passed git apply --check, so focus on semantic quality.

Return ONLY valid JSON:

{
  "judgements": [
    {
      "index": 0,
      "decision": "accept | reject",
      "criteria": {
        "issue_relevance": true,
        "repair_intent_alignment": true,
        "single_decision": true,
        "near_miss_plausibility": true,
        "behavioral_non_equivalence": true,
        "non_arbitrary": true
      },
      "behavioral_difference": "specific behavior that differs from golden",
      "reason": "short explanation"
    }
  ]
}
"""

EXPLORATION_SYSTEM_PROMPT = """You are BRATA's repository exploration agent for semantic mutation generation.

Use repository tools to build a compact, factual context package for a later
no-tool mutation generator. Do not generate mutation patches.

Focus on:
- exact touched files and line regions from the golden patch,
- surrounding function/class declarations,
- helper functions and invariants used by the repair,
- nearby tests that reveal current coverage,
- concrete repair intents and plausible near-miss mutation axes.

Return ONLY valid JSON:

{
  "repo_context": {
    "relevant_files": ["repo/relative/path"],
    "touched_symbols": ["function/class/helper names"],
    "relevant_snippets": [
      {"file": "repo/relative/path", "lines": "start-end", "summary": "what matters"}
    ],
    "existing_test_observations": ["brief factual observations"],
    "repair_intents": ["specific golden-patch semantic intents"],
    "mutation_axes": [
      {
        "axis": "short label",
        "target_intent": "repair intent it weakens",
        "plausible_failure_mode": "behavioral difference to target",
        "likely_files": ["repo/relative/path"]
      }
    ],
    "constraints": ["compile/apply constraints learned from repo"]
  }
}
"""

NO_TOOL_GENERATION_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "You have repository search tools. You MUST inspect the base repository before the\n"
    "final answer. Prefer:\n"
    "- files touched by the golden_patch,\n"
    "- nearby helper functions,\n"
    "- relevant caller/callee context,\n"
    "- nearby existing tests,\n"
    "- issue-related validation or error-handling paths.\n",
    "You do not have repository tools in this step. You MUST use the provided\n"
    "repo_context JSON, golden_patch, and issue description as your grounding.\n",
)


class MutationGenerationError(RuntimeError):
    def __init__(self, message: str, *, trace: list[dict[str, Any]], final_text: str):
        super().__init__(message)
        self.trace = trace
        self.final_text = final_text


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:160] or "unknown"


def _parse_instance_id(instance_id: str) -> tuple[str, int] | None:
    m = re.match(r"^[^_]+__(.+)-(\d+)$", instance_id or "")
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _project_name(row: dict[str, Any]) -> str:
    project = str(row.get("project_name") or "").strip()
    if project:
        return project
    parsed = _parse_instance_id(str(row.get("instance_id") or ""))
    return parsed[0] if parsed else "project"


def _docker_image(row: dict[str, Any], namespace: str) -> str:
    tag = str(row.get("image_tag") or "").strip()
    if not tag:
        project = _project_name(row)
        pull = row.get("pull_number")
        if pull is None:
            parsed = _parse_instance_id(str(row.get("instance_id") or ""))
            pull = parsed[1] if parsed else None
        if pull is not None:
            tag = f"{project}:{pull}"
    return apply_mirror_registry(normalize_brata_image_tag(tag, namespace=namespace))


def _paths_from_patch(text: str) -> list[str]:
    paths: list[str] = []
    for line in (text or "").splitlines():
        m = re.match(r"^(?:---|\+\+\+) [ab]/(.+)$", line)
        if not m:
            continue
        p = m.group(1).strip()
        if p and p != "/dev/null" and p not in paths:
            paths.append(p)
    return paths[:40]


def _changed_regions_from_patch(text: str, *, context: int = 60) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    current_file = ""
    for line in (text or "").splitlines():
        m_file = re.match(r"^\+\+\+ b/(.+)$", line)
        if m_file:
            p = m_file.group(1).strip()
            current_file = "" if p == "/dev/null" else p
            continue
        m_hunk = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if not m_hunk or not current_file:
            continue
        old_start = int(m_hunk.group(1))
        old_count = int(m_hunk.group(2) or "1")
        start = max(1, old_start - context)
        end = old_start + max(old_count, 1) + context
        region = {"file": current_file, "start_line": start, "end_line": end}
        if region not in regions:
            regions.append(region)
    return regions[:12]


def _sanitize_repo_path(path: str) -> str:
    rel = (path or "").replace("\\", "/").strip().lstrip("/")
    if not rel or rel.startswith("../") or "/../" in rel:
        raise ValueError(f"unsafe repo path: {path!r}")
    return rel


def _normalize_proxy_value(value: str) -> str:
    value = (value or "").strip()
    if re.fullmatch(r"\d{2,5}", value):
        return f"http://127.0.0.1:{value}"
    return value


def _docker_proxy_values() -> tuple[str, str, str]:
    docker_http_proxy = os.environ.get("BRATA_DOCKER_HTTP_PROXY", "").strip()
    http_proxy = (
        docker_http_proxy
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    https_proxy = (
        os.environ.get("BRATA_DOCKER_HTTPS_PROXY")
        or docker_http_proxy
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or http_proxy
    ).strip()
    no_proxy = (
        os.environ.get("BRATA_DOCKER_NO_PROXY")
        or os.environ.get("NO_PROXY")
        or os.environ.get("no_proxy")
        or ""
    ).strip()
    return _normalize_proxy_value(http_proxy), _normalize_proxy_value(https_proxy), no_proxy


def _docker_proxy_bootstrap_inline() -> str:
    return (
        'HTTP_PROXY_EFFECTIVE="${HTTP_PROXY:-${http_proxy:-}}"; '
        'HTTPS_PROXY_EFFECTIVE="${HTTPS_PROXY:-${https_proxy:-$HTTP_PROXY_EFFECTIVE}}"; '
        'if [ -n "$HTTP_PROXY_EFFECTIVE" ]; then git config --global http.proxy "$HTTP_PROXY_EFFECTIVE"; fi; '
        'if [ -n "$HTTPS_PROXY_EFFECTIVE" ]; then git config --global https.proxy "$HTTPS_PROXY_EFFECTIVE"; fi; '
    )


def _docker_run_base(docker_network: str) -> list[str]:
    cmd = ["docker", "run", "--rm"]
    if docker_network:
        cmd += ["--network", docker_network]
    http_proxy, https_proxy, no_proxy = _docker_proxy_values()
    if http_proxy:
        cmd += ["-e", f"HTTP_PROXY={http_proxy}", "-e", f"http_proxy={http_proxy}"]
    if https_proxy:
        cmd += ["-e", f"HTTPS_PROXY={https_proxy}", "-e", f"https_proxy={https_proxy}"]
    if no_proxy:
        cmd += ["-e", f"NO_PROXY={no_proxy}", "-e", f"no_proxy={no_proxy}"]
    return cmd


def _docker_repo_cmd(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    command: str,
    timeout: int,
    docker_network: str,
) -> str:
    inner = (
        "set -euo pipefail; "
        f"cd {shlex.quote(container_repo)}; "
        "git config --global --add safe.directory \"$PWD\" 2>/dev/null || true; "
        f"{_docker_proxy_bootstrap_inline()}"
        "git clean -fdx >/dev/null 2>&1 || true; "
        "git reset --hard >/dev/null 2>&1 || true; "
        f"git checkout -f {shlex.quote(base_commit)} >/dev/null; "
        f"{command}"
    )
    cmd = [*_docker_run_base(docker_network), image, "bash", "-lc", inner]
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return "ERROR: docker not found"
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return f"ERROR: timeout\nSTDOUT:\n{out[-2000:]}\nSTDERR:\n{err[-2000:]}"

    out = proc.stdout or ""
    err = proc.stderr or ""
    if proc.returncode != 0:
        return f"ERROR: exit={proc.returncode}\nSTDOUT:\n{out[-4000:]}\nSTDERR:\n{err[-4000:]}"
    return out[-12000:] or "(empty)"


def _docker_read_base_file(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    rel_path: str,
    timeout: int,
    docker_network: str,
) -> tuple[bool, str]:
    rel = _sanitize_repo_path(rel_path)
    inner = (
        "set -euo pipefail; "
        f"cd {shlex.quote(container_repo)}; "
        "git config --global --add safe.directory \"$PWD\" 2>/dev/null || true; "
        f"{_docker_proxy_bootstrap_inline()}"
        "git clean -fdx >/dev/null 2>&1 || true; "
        "git reset --hard >/dev/null 2>&1 || true; "
        f"git checkout -f {shlex.quote(base_commit)} >/dev/null; "
        f"cat {shlex.quote(rel)}"
    )
    cmd = [*_docker_run_base(docker_network), image, "bash", "-lc", inner]
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return False, "docker not found"
    except subprocess.TimeoutExpired as exc:
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return False, f"timeout reading {rel}: {err[-1000:]}"
    if proc.returncode != 0:
        return False, f"read {rel} failed exit={proc.returncode}: {(proc.stderr or proc.stdout)[-2000:]}"
    return True, proc.stdout or ""


def _patch_from_structured_edits(
    *,
    mutation: dict[str, Any],
    image: str,
    container_repo: str,
    base_commit: str,
    timeout: int,
    docker_network: str,
) -> tuple[bool, str]:
    raw_edits = mutation.get("edits")
    if raw_edits is None and isinstance(mutation.get("edit"), dict):
        raw_edits = [mutation["edit"]]
    if not isinstance(raw_edits, list) or not raw_edits:
        return False, "mutation has no structured edits"

    baseline: dict[str, str] = {}
    working: dict[str, str] = {}

    for idx, edit in enumerate(raw_edits, start=1):
        if not isinstance(edit, dict):
            return False, f"edit {idx}: must be object"
        op = str(edit.get("op") or edit.get("type") or "replace").strip()
        rel = normalize_repo_rel_path(str(edit.get("file") or ""))
        if not rel:
            return False, f"edit {idx}: missing file"
        try:
            rel = _sanitize_repo_path(rel)
        except ValueError as exc:
            return False, f"edit {idx}: {exc}"
        if rel not in baseline:
            ok, text = _docker_read_base_file(
                image=image,
                container_repo=container_repo,
                base_commit=base_commit,
                rel_path=rel,
                timeout=timeout,
                docker_network=docker_network,
            )
            if not ok:
                return False, f"edit {idx}: {text}"
            baseline[rel] = text
            working[rel] = text

        if op == "replace":
            start = int(edit.get("start_line") or 0)
            end = int(edit.get("end_line") or 0)
            new_text = str(edit.get("new_text") or "")
            new_lines, emsg = apply_replace(split_lines(working[rel]), start, end, new_text)
            if new_lines is None:
                return False, f"edit {idx}: replace failed: {emsg}"
            working[rel] = join_lines(new_lines)
        elif op == "insert":
            start = int(edit.get("start_line") or 0)
            end = int(edit.get("end_line") or 0)
            position = str(edit.get("position") or "after_region")
            if position not in {"before_region", "after_region"}:
                return False, f"edit {idx}: invalid insert position {position!r}"
            text = str(edit.get("text") or edit.get("new_text") or "")
            new_lines, emsg = apply_insert(split_lines(working[rel]), start, end, position, text)  # type: ignore[arg-type]
            if new_lines is None:
                return False, f"edit {idx}: insert failed: {emsg}"
            working[rel] = join_lines(new_lines)
        elif op == "exact_replace":
            old_text = str(edit.get("old_text") or "")
            new_text = str(edit.get("new_text") or "")
            if not old_text:
                return False, f"edit {idx}: exact_replace missing old_text"
            count = working[rel].count(old_text)
            if count != 1:
                return False, f"edit {idx}: exact_replace old_text matches {count} times"
            working[rel] = working[rel].replace(old_text, new_text, 1)
        else:
            return False, f"edit {idx}: unsupported op {op!r}"

    patch = rebuild_extra_test_patch(baseline, working)
    if not patch.strip():
        return False, "structured edits produced empty patch"
    return True, patch


def _docker_patch_check(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    patch: str,
    timeout: int,
    docker_network: str,
) -> tuple[bool, str]:
    patch_text = patch if patch.endswith("\n") else patch + "\n"
    with tempfile.TemporaryDirectory(prefix="semantic_mut_patch_") as td:
        patch_path = Path(td) / "candidate.patch"
        patch_path.write_text(patch_text, encoding="utf-8")
        inner = (
            "set -euo pipefail; "
            f"cd {shlex.quote(container_repo)}; "
            "git config --global --add safe.directory \"$PWD\" 2>/dev/null || true; "
            f"{_docker_proxy_bootstrap_inline()}"
            "git clean -fdx >/dev/null 2>&1 || true; "
            "git reset --hard >/dev/null 2>&1 || true; "
            f"git checkout -f {shlex.quote(base_commit)} >/dev/null; "
            "git apply --check --ignore-space-change --ignore-whitespace /patches/candidate.patch"
        )
        cmd = [
            *_docker_run_base(docker_network),
            "-v", f"{Path(td).resolve()}:/patches:ro",
            image,
            "bash", "-lc", inner,
        ]
        try:
            proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return False, "docker not found"
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return False, f"timeout\nSTDOUT:\n{out[-2000:]}\nSTDERR:\n{err[-2000:]}"
        if proc.returncode == 0:
            return True, "git apply --check ok"
        return False, f"exit={proc.returncode}\nSTDOUT:\n{(proc.stdout or '')[-4000:]}\nSTDERR:\n{(proc.stderr or '')[-4000:]}"


def _docker_compile_check(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    patch: str,
    compile_cmd: str,
    sanitize_build_run: bool,
    timeout: int,
    docker_network: str,
) -> tuple[bool, str]:
    patch_text = patch if patch.endswith("\n") else patch + "\n"
    with tempfile.TemporaryDirectory(prefix="semantic_mut_compile_") as td:
        patch_path = Path(td) / "candidate.patch"
        patch_path.write_text(patch_text, encoding="utf-8")
        inner = r"""set -euo pipefail
REPO="$CONTAINER_REPO"
cd "$REPO"
git config --global --add safe.directory "$REPO" 2>/dev/null || true
HTTP_PROXY_EFFECTIVE="${HTTP_PROXY:-${http_proxy:-}}"
HTTPS_PROXY_EFFECTIVE="${HTTPS_PROXY:-${https_proxy:-$HTTP_PROXY_EFFECTIVE}}"
if [ -n "$HTTP_PROXY_EFFECTIVE" ]; then git config --global http.proxy "$HTTP_PROXY_EFFECTIVE"; fi
if [ -n "$HTTPS_PROXY_EFFECTIVE" ]; then git config --global https.proxy "$HTTPS_PROXY_EFFECTIVE"; fi
git clean -fdx >/dev/null 2>&1 || true
git reset --hard >/dev/null 2>&1 || true
git checkout -f "$BASE_COMMIT" >/dev/null
git apply --ignore-space-change --ignore-whitespace --whitespace=fix /patches/candidate.patch

if [ -n "$COMPILE_CMD" ]; then
  bash -lc "$COMPILE_CMD"
else
  BUILD_SCRIPT=""
  if [ -f "$REPO/build_run.sh" ]; then
    BUILD_SCRIPT="$REPO/build_run.sh"
  elif [ -f /home/build_run.sh ]; then
    BUILD_SCRIPT=/home/build_run.sh
  else
    echo "NO_COMPILE_CMD_OR_BUILD_RUN_SH" >&2
    exit 3
  fi
  RUN_SCRIPT="$BUILD_SCRIPT"
  if grep -Eq '(^|[;&|][[:space:]]*)(command[[:space:]]+)?git[[:space:]]+(checkout|reset|clean)\b' "$BUILD_SCRIPT"; then
    echo "WARNING_BUILD_RUN_CONTAINS_REPO_RESET:$BUILD_SCRIPT" >&2
  fi
  if [ "$SANITIZE_BUILD_RUN" = "1" ]; then
    RUN_SCRIPT=/tmp/semantic_mut_build_run_sanitized.sh
    : > "$RUN_SCRIPT"
    reset_re='(^|[;&|][[:space:]]*)(command[[:space:]]+)?git[[:space:]]+(checkout|reset|clean)([[:space:]]|$)'
    test_re='^[[:space:]]*(ctest|make[[:space:]]+test|make[[:space:]]+check|ninja[[:space:]]+test|ninja[[:space:]]+check|pytest|python3?[[:space:]]+-m[[:space:]]+pytest|cargo[[:space:]]+test|go[[:space:]]+test|meson[[:space:]]+test|./[^[:space:]]*test[^[:space:]]*)([[:space:]]|$)'
    while IFS= read -r line || [ -n "$line" ]; do
      if [[ "$line" =~ $reset_re ]]; then
        echo "SANITIZED_BUILD_RUN_REMOVED: $line" >&2
        continue
      fi
      if [[ "$line" =~ $test_re ]]; then
        echo "SANITIZED_BUILD_RUN_REMOVED_TEST: $line" >&2
        continue
      fi
      printf '%s\n' "$line" >> "$RUN_SCRIPT"
    done < "$BUILD_SCRIPT"
    chmod +x "$RUN_SCRIPT"
  fi
  bash "$RUN_SCRIPT"
fi
"""
        cmd = [
            *_docker_run_base(docker_network),
            "-e", f"BASE_COMMIT={base_commit}",
            "-e", f"CONTAINER_REPO={container_repo}",
            "-e", f"COMPILE_CMD={compile_cmd}",
            "-e", f"SANITIZE_BUILD_RUN={1 if sanitize_build_run else 0}",
            "-v", f"{Path(td).resolve()}:/patches:ro",
            image,
            "bash", "-lc", inner,
        ]
        try:
            proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return False, "docker not found"
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return False, f"timeout\nSTDOUT:\n{out[-4000:]}\nSTDERR:\n{err[-4000:]}"
        if proc.returncode == 0:
            return True, "compile_check ok"
        return False, (
            f"exit={proc.returncode}\n"
            f"STDOUT:\n{(proc.stdout or '')[-6000:]}\n"
            f"STDERR:\n{(proc.stderr or '')[-6000:]}"
        )


def _make_repo_tools(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    timeout: int,
    changed_files: list[str],
    changed_regions: list[dict[str, Any]],
    docker_network: str,
):
    @tool
    def list_changed_files() -> str:
        """Return repo-relative source files touched by the golden patch."""
        return "\n".join(changed_files) if changed_files else "(golden patch has no file paths)"

    @tool
    def read_changed_file_regions() -> str:
        """Read base source snippets around the golden patch hunks."""
        if not changed_regions:
            return "(golden patch has no readable hunk regions)"
        blocks: list[str] = []
        for region in changed_regions[:8]:
            rel = _sanitize_repo_path(str(region["file"]))
            start = int(region["start_line"])
            end = int(region["end_line"])
            header = shlex.quote(f"\n### {rel}:{start}-{end}\n")
            cmd = f"printf %s {header}; nl -ba {shlex.quote(rel)} | sed -n {shlex.quote(f'{start},{end}p')}"
            blocks.append(_docker_repo_cmd(
                image=image,
                container_repo=container_repo,
                base_commit=base_commit,
                command=cmd,
                timeout=timeout,
                docker_network=docker_network,
            ))
        return "\n".join(blocks)[-16000:] or "(empty)"

    @tool
    def search_code(pattern: str, file_glob: str = "*") -> str:
        """Search base repository code using ripgrep. pattern is a regex; file_glob narrows files."""
        pat = (pattern or "").strip()
        glob = (file_glob or "*").strip()
        if not pat:
            return "ERROR: empty pattern"
        if len(pat) > 300 or len(glob) > 120:
            return "ERROR: pattern/glob too long"
        cmd = (
            "if command -v rg >/dev/null 2>&1; then "
            f"rg -n --hidden -g {shlex.quote(glob)} -- {shlex.quote(pat)} . | head -200; "
            "else "
            f"grep -RIn --exclude-dir=.git -- {shlex.quote(pat)} . | head -200; "
            "fi"
        )
        return _docker_repo_cmd(
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            command=cmd,
            timeout=timeout,
            docker_network=docker_network,
        )

    @tool
    def read_file(path: str, start_line: int = 1, end_line: int = 220) -> str:
        """Read a repo-relative file range from the base commit with line numbers."""
        try:
            rel = _sanitize_repo_path(path)
        except ValueError as exc:
            return f"ERROR: {exc}"
        start = max(1, int(start_line or 1))
        end = max(start, min(int(end_line or start + 219), start + 399))
        cmd = f"nl -ba {shlex.quote(rel)} | sed -n {shlex.quote(f'{start},{end}p')}"
        return _docker_repo_cmd(
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            command=cmd,
            timeout=timeout,
            docker_network=docker_network,
        )

    @tool
    def list_files(pattern: str = "") -> str:
        """List repo files, optionally filtering by a regex pattern."""
        pat = (pattern or "").strip()
        if len(pat) > 200:
            return "ERROR: pattern too long"
        if pat:
            cmd = f"git ls-files | grep -E -- {shlex.quote(pat)} | head -300"
        else:
            cmd = "git ls-files | head -300"
        return _docker_repo_cmd(
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            command=cmd,
            timeout=timeout,
            docker_network=docker_network,
        )

    return [list_changed_files, read_changed_file_regions, search_code, read_file, list_files]


def _metadata_block(row: dict[str, Any], *, variants: int, changed_files: list[str]) -> str:
    iid = row.get("instance_id", "unknown")
    issue = str(row.get("issue_description") or row.get("problem_statement") or "")[:12000]
    golden = str(row.get("golden_patch") or "")[:18000]
    test_patch = str(row.get("test_patch") or "")[:6000]
    return (
        f"instance_id: {iid}\n"
        f"required_mutations: {variants}\n"
        f"changed_files_from_golden_patch: {json.dumps(changed_files, ensure_ascii=False)}\n"
        "Suggested first tool: read_changed_file_regions\n\n"
        f"## issue_description\n{issue or '(empty)'}\n\n"
        f"## golden_patch\n{golden}\n\n"
        f"## original suite/test_patch excerpt\n{test_patch or '(empty)'}\n"
    )


def _invoke_agent(
    *,
    row: dict[str, Any],
    image: str,
    container_repo: str,
    base_commit: str,
    variants: int,
    max_tool_steps: int,
    tool_timeout: int,
    docker_network: str,
    temperature: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, dict[str, Any]]:
    llm = get_pbt_llm(temperature=temperature)
    if llm is None:
        raise RuntimeError("no LLM configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY")

    changed_files = _paths_from_patch(str(row.get("golden_patch") or ""))
    changed_regions = _changed_regions_from_patch(str(row.get("golden_patch") or ""))
    tools = _make_repo_tools(
        image=image,
        container_repo=container_repo,
        base_commit=base_commit,
        timeout=tool_timeout,
        changed_files=changed_files,
        changed_regions=changed_regions,
        docker_network=docker_network,
    )
    tool_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT + f"\nReturn at most {variants} mutate entries."),
        HumanMessage(content=_metadata_block(row, variants=variants, changed_files=changed_files)),
    ]
    trace: list[dict[str, Any]] = []
    token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    used_tool = False
    final_text = ""
    t0 = time.monotonic()

    for step in range(max_tool_steps):
        print(f"  llm_step={step} invoke", flush=True)
        ai_msg = llm_with_tools.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(token_usage, usage)
        messages.append(ai_msg)
        content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        trace.append({
            "step": step,
            "role": "assistant",
            "content": content,
            "token_usage": usage,
            "tool_calls": [
                {"name": tc.get("name"), "args": tc.get("args", {})}
                for tc in tool_calls
                if isinstance(tc, dict)
            ],
        })

        if not tool_calls:
            final_text = content
            if used_tool:
                break
            messages.append(HumanMessage(content="Use at least one repository tool before producing final JSON."))
            continue

        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "")
            args = tc.get("args") or {}
            tool_call_id = str(tc.get("id") or f"tool_{step}_{name}")
            print(f"  llm_step={step} tool={name}", flush=True)
            if name in tool_by_name:
                try:
                    result = tool_by_name[name].invoke(args)
                except Exception as exc:  # noqa: BLE001
                    result = f"ERROR: tool {name} failed: {exc}"
            else:
                result = f"ERROR: unknown tool {name}"
            used_tool = True
            result_text = str(result)[-12000:]
            print(f"  llm_step={step} tool={name} done chars={len(str(result))}", flush=True)
            messages.append(ToolMessage(content=result_text, tool_call_id=tool_call_id))
            trace.append({"step": step, "role": "tool", "name": name, "content": result_text})

    if not final_text:
        print("  llm_final invoke", flush=True)
        messages.append(HumanMessage(content="Stop using tools and return the final JSON object now."))
        ai_msg = llm.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(token_usage, usage)
        final_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        trace.append({"step": max_tool_steps, "role": "assistant_final", "content": final_text, "tool_calls": [], "token_usage": usage})

    doc = None
    last_error = ""
    candidate_texts = [final_text] + [
        str(item.get("content") or "")
        for item in reversed(trace)
        if item.get("role") in {"assistant", "assistant_final", "assistant_repair"}
    ]
    for text in candidate_texts:
        if not text.strip():
            continue
        try:
            doc = _extract_json_object(text)
            final_text = text
            break
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)

    for repair_idx in range(2):
        if doc is not None:
            break
        print(f"  llm_repair={repair_idx + 1} invoke", flush=True)
        messages.append(HumanMessage(content=(
            "Your previous response was not parseable JSON. Return ONLY one valid JSON object now. "
            "Do not call tools. Do not include markdown. The object must have a top-level "
            '"mutations" array with mutate/no_mutation entries and unified_diff strings.'
        )))
        ai_msg = llm.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(token_usage, usage)
        final_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        trace.append({
            "step": max_tool_steps + repair_idx + 1,
            "role": "assistant_repair",
            "content": final_text,
            "tool_calls": [],
            "token_usage": usage,
        })
        try:
            doc = _extract_json_object(final_text)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)

    if doc is None:
        raise MutationGenerationError(
            last_error or "No JSON object found in model output",
            trace=trace,
            final_text=final_text,
        )
    mutations = doc.get("mutations")
    if not isinstance(mutations, list):
        raise MutationGenerationError("LLM output missing mutations list", trace=trace, final_text=final_text)
    metrics = {
        "runtime_sec": round(time.monotonic() - t0, 3),
        "llm_token_usage": token_usage,
        "temperature": temperature,
    }
    return mutations, trace, final_text, metrics


def _invoke_repo_exploration(
    *,
    row: dict[str, Any],
    image: str,
    container_repo: str,
    base_commit: str,
    max_tool_steps: int,
    tool_timeout: int,
    docker_network: str,
    temperature: float | None = 0.2,
) -> tuple[dict[str, Any], list[dict[str, Any]], str, dict[str, Any]]:
    llm = get_pbt_llm(temperature=temperature)
    if llm is None:
        raise RuntimeError("no LLM configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY")

    changed_files = _paths_from_patch(str(row.get("golden_patch") or ""))
    changed_regions = _changed_regions_from_patch(str(row.get("golden_patch") or ""))
    tools = _make_repo_tools(
        image=image,
        container_repo=container_repo,
        base_commit=base_commit,
        timeout=tool_timeout,
        changed_files=changed_files,
        changed_regions=changed_regions,
        docker_network=docker_network,
    )
    tool_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages: list[Any] = [
        SystemMessage(content=EXPLORATION_SYSTEM_PROMPT),
        HumanMessage(content=_metadata_block(row, variants=0, changed_files=changed_files)),
    ]
    trace: list[dict[str, Any]] = []
    token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    used_tool = False
    final_text = ""
    t0 = time.monotonic()

    for step in range(max_tool_steps):
        print(f"  explore_step={step} invoke", flush=True)
        ai_msg = llm_with_tools.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(token_usage, usage)
        messages.append(ai_msg)
        content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        trace.append({
            "step": step,
            "role": "assistant_explore",
            "content": content,
            "token_usage": usage,
            "tool_calls": [
                {"name": tc.get("name"), "args": tc.get("args", {})}
                for tc in tool_calls
                if isinstance(tc, dict)
            ],
        })
        if not tool_calls:
            final_text = content
            if used_tool:
                break
            messages.append(HumanMessage(content="Use at least one repository tool before producing repo_context JSON."))
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "")
            args = tc.get("args") or {}
            tool_call_id = str(tc.get("id") or f"explore_tool_{step}_{name}")
            print(f"  explore_step={step} tool={name}", flush=True)
            if name in tool_by_name:
                try:
                    result = tool_by_name[name].invoke(args)
                except Exception as exc:  # noqa: BLE001
                    result = f"ERROR: tool {name} failed: {exc}"
            else:
                result = f"ERROR: unknown tool {name}"
            used_tool = True
            result_text = str(result)[-12000:]
            print(f"  explore_step={step} tool={name} done chars={len(str(result))}", flush=True)
            messages.append(ToolMessage(content=result_text, tool_call_id=tool_call_id))
            trace.append({"step": step, "role": "tool", "name": name, "content": result_text})

    if not final_text:
        print("  explore_final invoke", flush=True)
        messages.append(HumanMessage(content="Stop using tools and return the final repo_context JSON object now."))
        ai_msg = llm.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(token_usage, usage)
        final_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        trace.append({"step": max_tool_steps, "role": "assistant_explore_final", "content": final_text, "tool_calls": [], "token_usage": usage})

    try:
        doc = _extract_json_object(final_text)
    except Exception:
        # Fall back to a deterministic minimal context instead of failing the whole instance.
        doc = {
            "repo_context": {
                "relevant_files": changed_files,
                "touched_symbols": [],
                "relevant_snippets": [],
                "existing_test_observations": [],
                "repair_intents": [],
                "mutation_axes": [],
                "constraints": ["exploration JSON parse failed; use golden patch line context only"],
                "raw_exploration_text": final_text[-8000:],
            }
        }
    repo_context = doc.get("repo_context") if isinstance(doc.get("repo_context"), dict) else doc
    metrics = {
        "runtime_sec": round(time.monotonic() - t0, 3),
        "llm_token_usage": token_usage,
        "temperature": temperature,
    }
    return repo_context, trace, final_text, metrics


def _invoke_no_tool_generator(
    *,
    row: dict[str, Any],
    repo_context: dict[str, Any],
    variants: int,
    temperature: float | None = None,
    sample_idx: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, dict[str, Any]]:
    llm = get_pbt_llm(temperature=temperature)
    if llm is None:
        raise RuntimeError("no LLM configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY")
    changed_files = _paths_from_patch(str(row.get("golden_patch") or ""))
    prompt = (
        _metadata_block(row, variants=variants, changed_files=changed_files)
        + "\n## repo_context\n"
        + json.dumps(repo_context, ensure_ascii=False, indent=2)[:30000]
        + f"\n\nsample_index: {sample_idx}\n"
        + "Generate diverse mutations from this grounded context. Return ONLY valid JSON.\n"
    )
    token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    trace: list[dict[str, Any]] = []
    t0 = time.monotonic()
    msg = llm.invoke([
        SystemMessage(content=NO_TOOL_GENERATION_SYSTEM_PROMPT + f"\nReturn at most {variants} mutate entries."),
        HumanMessage(content=prompt),
    ])
    usage = extract_token_usage(msg)
    add_token_usage(token_usage, usage)
    final_text = msg.content if isinstance(msg.content, str) else str(msg.content)
    trace.append({
        "step": f"no_tool_sample_{sample_idx}",
        "role": "assistant_no_tool_generation",
        "content": final_text,
        "tool_calls": [],
        "token_usage": usage,
        "temperature": temperature,
    })
    doc = None
    last_error = ""
    for repair_idx in range(2):
        try:
            doc = _extract_json_object(final_text)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        msg = llm.invoke([
            SystemMessage(content=NO_TOOL_GENERATION_SYSTEM_PROMPT),
            HumanMessage(content=(
                "Your previous response was not parseable JSON. Return ONLY one valid JSON object "
                "with top-level mutations array. Do not use markdown.\n\n"
                f"previous_error: {last_error}\n"
                f"previous_response:\n{final_text[-8000:]}"
            )),
        ])
        usage = extract_token_usage(msg)
        add_token_usage(token_usage, usage)
        final_text = msg.content if isinstance(msg.content, str) else str(msg.content)
        trace.append({
            "step": f"no_tool_sample_{sample_idx}_repair_{repair_idx + 1}",
            "role": "assistant_no_tool_generation_repair",
            "content": final_text,
            "tool_calls": [],
            "token_usage": usage,
            "temperature": temperature,
        })
    if doc is None:
        raise MutationGenerationError(
            last_error or "No JSON object found in no-tool generator output",
            trace=trace,
            final_text=final_text,
        )
    mutations = doc.get("mutations")
    if not isinstance(mutations, list):
        raise MutationGenerationError("LLM output missing mutations list", trace=trace, final_text=final_text)
    metrics = {
        "runtime_sec": round(time.monotonic() - t0, 3),
        "llm_token_usage": token_usage,
        "temperature": temperature,
        "mode": "no_tool_generation",
    }
    return [m for m in mutations if isinstance(m, dict)], trace, final_text, metrics


def _parse_mutations_from_text(text: str) -> list[dict[str, Any]]:
    doc = _extract_json_object(text)
    mutations = doc.get("mutations")
    if not isinstance(mutations, list):
        raise ValueError("LLM output missing mutations list")
    return [m for m in mutations if isinstance(m, dict)]


def _parse_temperatures(text: str) -> list[float]:
    values: list[float] = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    return values


def _repair_invalid_mutations(
    *,
    row: dict[str, Any],
    image: str,
    container_repo: str,
    base_commit: str,
    valid: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    variants: int,
    trace: list[dict[str, Any]],
    tool_timeout: int,
    max_rounds: int,
    compile_check: bool,
    compile_cmd: str,
    compile_timeout: int,
    sanitize_build_run: bool,
    docker_network: str,
    temperature: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metrics: dict[str, Any] = {
        "runtime_sec": 0.0,
        "llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    if not invalid or len(valid) >= variants or max_rounds <= 0:
        return valid, invalid, metrics
    llm = get_pbt_llm(temperature=temperature)
    if llm is None:
        return valid, invalid, metrics

    issue = str(row.get("issue_description") or row.get("problem_statement") or "")[:8000]
    golden = str(row.get("golden_patch") or "")[:14000]
    current_invalid = invalid

    for round_idx in range(max_rounds):
        slots = max(0, variants - len(valid))
        if slots <= 0 or not current_invalid:
            break
        feedback = []
        for item in current_invalid[:slots]:
            feedback.append({
                "mutation_id": item.get("mutation_id") or item.get("mutation_type") or "unknown",
                "mutation_type": item.get("mutation_type"),
                "rationale": item.get("rationale"),
                "apply_error": item.get("apply_error"),
                "compile_error": item.get("compile_error"),
                "validation_error": item.get("validation_error"),
                "bad_patch": item.get("unified_diff", "")[:6000],
            })
        print(f"  llm_apply_repair round={round_idx + 1} invalid={len(feedback)}", flush=True)
        round_t0 = time.monotonic()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT + (
                "\nYou are repairing candidate patches after apply/compile validation failures. "
                "Do not change the mutation idea. Preserve mutation_type, repair_intent_targeted, "
                "target_failure_mode, and the single semantic decision. Only fix patch location, "
                "line ranges, missing unchanged scaffolding, or compile/apply details."
            )),
            HumanMessage(content=(
            "Some generated mutations failed validation against the base commit. "
            "Failures may be git apply errors or compile/build errors. "
            "Return ONLY valid JSON with replacement mutations. Preserve the semantic intent; "
            "do not replace the failure mode with a different mutation idea. "
                "Prefer structured line edits in the edits array instead of unified_diff. "
                "Use line numbers from the base commit snippets/golden patch context.\n\n"
                f"instance_id: {row.get('instance_id')}\n"
                f"needed_valid_mutations: {slots}\n\n"
                f"## issue_description\n{issue}\n\n"
                f"## golden_patch\n{golden}\n\n"
                f"## invalid_mutations_with_apply_errors\n{json.dumps(feedback, ensure_ascii=False, indent=2)}"
            )),
        ]
        ai_msg = llm.invoke(messages)
        usage = extract_token_usage(ai_msg)
        add_token_usage(metrics["llm_token_usage"], usage)
        metrics["runtime_sec"] = round(float(metrics["runtime_sec"]) + (time.monotonic() - round_t0), 3)
        text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        trace.append({
            "step": f"apply_repair_{round_idx + 1}",
            "role": "assistant_apply_repair",
            "content": text,
            "tool_calls": [],
            "token_usage": usage,
        })
        try:
            repaired = _parse_mutations_from_text(text)
        except Exception as exc:  # noqa: BLE001
            current_invalid = [{
                "mutation_id": f"repair_round_{round_idx + 1}",
                "mutation_type": "json_parse_failure",
                "apply_error": str(exc),
                "unified_diff": text,
            }]
            continue

        previous_invalid = current_invalid
        current_invalid = []
        saw_repair_mutation = False
        for item in repaired:
            if len(valid) >= variants:
                break
            if item.get("decision") != "mutate":
                continue
            saw_repair_mutation = True
            ok_materialized, materialized = _materialize_mutation_patch(
                mutation=item,
                image=image,
                container_repo=container_repo,
                base_commit=base_commit,
                timeout=tool_timeout,
                docker_network=docker_network,
            )
            if not ok_materialized:
                item["apply_error"] = materialized
                current_invalid.append(item)
                continue
            patch = materialized
            ok, detail = _docker_patch_check(
                image=image,
                container_repo=container_repo,
                base_commit=base_commit,
                patch=patch,
                timeout=tool_timeout,
                docker_network=docker_network,
            )
            item["apply_check"] = detail
            if not ok:
                item["apply_error"] = detail
                item["validation_error"] = detail
                current_invalid.append(item)
                continue
            if compile_check:
                ok_compile, compile_detail = _docker_compile_check(
                    image=image,
                    container_repo=container_repo,
                    base_commit=base_commit,
                    patch=patch,
                    compile_cmd=compile_cmd,
                    sanitize_build_run=sanitize_build_run,
                    timeout=compile_timeout,
                    docker_network=docker_network,
                )
                item["compile_check"] = compile_detail
                if not ok_compile:
                    item["compile_error"] = compile_detail
                    item["validation_error"] = compile_detail
                    current_invalid.append(item)
                    continue
            valid.append(item)
        if not saw_repair_mutation and not current_invalid:
            current_invalid = previous_invalid
        invalid = current_invalid

    return valid, invalid, metrics


def _judge_llm_mutations(
    *,
    row: dict[str, Any],
    mutations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metrics: dict[str, Any] = {
        "runtime_sec": 0.0,
        "llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "judge_error": "",
    }
    if not mutations:
        return [], [], metrics
    llm = get_pbt_llm()
    if llm is None:
        metrics["judge_error"] = "no LLM configured; kept apply-valid mutations without judge"
        for item in mutations:
            item["judge_decision"] = "error_keep"
            item["judge_error"] = metrics["judge_error"]
        return mutations, [], metrics

    issue = str(row.get("issue_description") or row.get("problem_statement") or "")[:10000]
    golden = str(row.get("golden_patch") or "")[:14000]
    docs: list[dict[str, Any]] = []
    for idx, item in enumerate(mutations):
        patch_text = str(item.get("unified_diff") or "")
        touched_files = sorted(set(_paths_from_patch(patch_text)))
        docs.append({
            "index": idx,
            "mutation_type": item.get("mutation_type"),
            "repair_intent_targeted": item.get("repair_intent_targeted"),
            "target_failure_mode": item.get("target_failure_mode"),
            "rationale": item.get("rationale") or item.get("why_plausible"),
            "why_localized": item.get("why_localized"),
            "patch_materialized_from": item.get("patch_materialized_from"),
            "n_structured_edits": len(item.get("edits") or []) if isinstance(item.get("edits"), list) else 0,
            "touched_files": touched_files,
            "n_touched_files": len(touched_files),
            "patch_excerpt": patch_text[:10000],
        })

    prompt = (
        f"instance_id: {row.get('instance_id')}\n\n"
        f"## issue_description\n{issue or '(empty)'}\n\n"
        f"## golden_patch\n{golden or '(empty)'}\n\n"
        f"## candidate_mutations\n{json.dumps(docs, indent=2, ensure_ascii=False)}\n"
    )
    t0 = time.monotonic()
    try:
        msg = llm.invoke([SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)])
        usage = extract_token_usage(msg)
        add_token_usage(metrics["llm_token_usage"], usage)
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        doc = _extract_json_object(text)
        metrics["runtime_sec"] = round(time.monotonic() - t0, 3)
        metrics["raw_response"] = text
    except Exception as exc:  # noqa: BLE001
        metrics["runtime_sec"] = round(time.monotonic() - t0, 3)
        metrics["judge_error"] = str(exc)
        for item in mutations:
            item["judge_decision"] = "error_keep"
            item["judge_error"] = str(exc)
        return mutations, [], metrics

    judgements = doc.get("judgements")
    if not isinstance(judgements, list):
        metrics["judge_error"] = "judge output missing judgements list"
        for item in mutations:
            item["judge_decision"] = "error_keep"
            item["judge_error"] = metrics["judge_error"]
        return mutations, [], metrics

    by_index: dict[int, dict[str, Any]] = {}
    for judgement in judgements:
        if not isinstance(judgement, dict):
            continue
        try:
            idx = int(judgement.get("index"))
        except (TypeError, ValueError):
            continue
        by_index[idx] = judgement

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    required = {
        "issue_relevance",
        "repair_intent_alignment",
        "single_decision",
        "near_miss_plausibility",
        "behavioral_non_equivalence",
        "non_arbitrary",
    }
    for idx, item in enumerate(mutations):
        judgement = by_index.get(idx)
        if not judgement:
            item["judge_decision"] = "reject"
            item["judge_reason"] = "missing judgement"
            rejected.append(item)
            continue
        criteria = judgement.get("criteria")
        if not isinstance(criteria, dict):
            criteria = {}
        passed_all = all(criteria.get(key) is True for key in required)
        decision = str(judgement.get("decision") or "").strip().lower()
        item["judge"] = judgement
        item["judge_decision"] = "accept" if decision == "accept" and passed_all else "reject"
        item["judge_reason"] = str(judgement.get("reason") or "")
        item["judge_behavioral_difference"] = str(judgement.get("behavioral_difference") or "")
        if item["judge_decision"] == "accept":
            accepted.append(item)
        else:
            rejected.append(item)
    return accepted, rejected, metrics


def _materialize_mutation_patch(
    *,
    mutation: dict[str, Any],
    image: str,
    container_repo: str,
    base_commit: str,
    timeout: int,
    docker_network: str,
) -> tuple[bool, str]:
    ok, patch_or_err = _patch_from_structured_edits(
        mutation=mutation,
        image=image,
        container_repo=container_repo,
        base_commit=base_commit,
        timeout=timeout,
        docker_network=docker_network,
    )
    if ok:
        mutation["unified_diff"] = patch_or_err
        mutation["patch_materialized_from"] = "edits"
        return True, patch_or_err

    patch = mutation.get("unified_diff")
    if isinstance(patch, str) and _looks_like_unified_diff(patch):
        mutation["patch_materialized_from"] = "unified_diff"
        return True, patch if patch.endswith("\n") else patch + "\n"
    return False, patch_or_err


def _normalize_mutations(row: dict[str, Any], mutations: list[dict[str, Any]], variants: int) -> list[dict[str, Any]]:
    iid = str(row.get("instance_id") or "unknown")
    golden = str(row.get("golden_patch") or "")
    norm_golden = golden if golden.endswith("\n") else (golden + "\n" if golden else "")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(mutations):
        if not isinstance(item, dict) or item.get("decision") != "mutate":
            continue
        patch = item.get("unified_diff")
        if not isinstance(patch, str):
            continue
        patch = patch if patch.endswith("\n") else patch + "\n"
        if not _looks_like_unified_diff(patch):
            continue
        if norm_golden and patch == norm_golden:
            continue
        if patch in seen:
            continue
        seen.add(patch)
        mtype = str(item.get("mutation_type") or f"variant_{idx + 1}").strip() or f"variant_{idx + 1}"
        out.append({
            "instance_id": iid,
            "mutation_id": f"llm_{len(out) + 1:03d}_{_safe_name(mtype)}",
            "source": "llm",
            "mutation_type": mtype,
            "target_failure_mode": str(item.get("target_failure_mode") or ""),
            "rationale": str(item.get("rationale") or ""),
            "repair_intent_targeted": str(item.get("repair_intent_targeted") or ""),
            "why_plausible": str(item.get("why_plausible") or ""),
            "why_localized": str(item.get("why_localized") or ""),
            "expected_to_pass_original_tests": str(item.get("expected_to_pass_original_tests") or ""),
            "anti_cheating_check": str(item.get("anti_cheating_check") or ""),
            "judge_decision": str(item.get("judge_decision") or ""),
            "judge_reason": str(item.get("judge_reason") or ""),
            "judge_behavioral_difference": str(item.get("judge_behavioral_difference") or ""),
            "judge": item.get("judge") if isinstance(item.get("judge"), dict) else {},
            "edit_scope": item.get("edit_scope") if isinstance(item.get("edit_scope"), dict) else {},
            "edits": item.get("edits") if isinstance(item.get("edits"), list) else [],
            "patch_materialized_from": str(item.get("patch_materialized_from") or ""),
            "apply_check": str(item.get("apply_check") or ""),
            "compile_check": str(item.get("compile_check") or ""),
            "patch": patch,
        })
        if len(out) >= variants:
            break
    return out


def _validate_llm_mutations(
    *,
    row: dict[str, Any],
    mutations: list[dict[str, Any]],
    image: str,
    container_repo: str,
    base_commit: str,
    variants: int,
    trace: list[dict[str, Any]],
    tool_timeout: int,
    repair_rounds: int,
    compile_check: bool,
    compile_cmd: str,
    compile_timeout: int,
    sanitize_build_run: bool,
    repair_temperature: float | None,
    docker_network: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metrics: dict[str, Any] = {
        "materialize_apply_check_runtime_sec": 0.0,
        "compile_check_runtime_sec": 0.0,
        "repair_runtime_sec": 0.0,
        "repair_llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in mutations:
        if not isinstance(item, dict) or item.get("decision") != "mutate":
            continue
        check_t0 = time.monotonic()
        ok_materialized, materialized = _materialize_mutation_patch(
            mutation=item,
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            timeout=tool_timeout,
            docker_network=docker_network,
        )
        metrics["materialize_apply_check_runtime_sec"] = round(
            float(metrics["materialize_apply_check_runtime_sec"]) + (time.monotonic() - check_t0),
            3,
        )
        if not ok_materialized:
            item["apply_error"] = materialized
            invalid.append(item)
            continue
        patch = materialized if materialized.endswith("\n") else materialized + "\n"
        if patch in seen:
            continue
        seen.add(patch)
        print(f"  apply_check mutation={item.get('mutation_type') or 'unknown'}", flush=True)
        check_t0 = time.monotonic()
        ok, detail = _docker_patch_check(
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            patch=patch,
            timeout=tool_timeout,
            docker_network=docker_network,
        )
        metrics["materialize_apply_check_runtime_sec"] = round(
            float(metrics["materialize_apply_check_runtime_sec"]) + (time.monotonic() - check_t0),
            3,
        )
        item["unified_diff"] = patch
        item["apply_check"] = detail
        if ok:
            print("  apply_check ok", flush=True)
            valid.append(item)
        else:
            item["apply_error"] = detail
            item["validation_error"] = detail
            invalid.append(item)
            print(f"  apply_check failed: {detail.splitlines()[0] if detail else 'unknown'}", flush=True)
    return valid, invalid, metrics


def _compile_llm_mutations(
    *,
    mutations: list[dict[str, Any]],
    image: str,
    container_repo: str,
    base_commit: str,
    compile_check: bool,
    compile_cmd: str,
    compile_timeout: int,
    sanitize_build_run: bool,
    variants: int,
    docker_network: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metrics = {"compile_check_runtime_sec": 0.0}
    if not compile_check:
        return mutations[:variants], [], metrics
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for item in mutations:
        patch = str(item.get("unified_diff") or "")
        if not patch.strip():
            item["compile_error"] = "missing unified_diff for compile check"
            item["validation_error"] = item["compile_error"]
            invalid.append(item)
            continue
        print(f"  compile_check mutation={item.get('mutation_type') or 'unknown'}", flush=True)
        compile_t0 = time.monotonic()
        ok_compile, compile_detail = _docker_compile_check(
            image=image,
            container_repo=container_repo,
            base_commit=base_commit,
            patch=patch,
            compile_cmd=compile_cmd,
            sanitize_build_run=sanitize_build_run,
            timeout=compile_timeout,
            docker_network=docker_network,
        )
        metrics["compile_check_runtime_sec"] = round(
            float(metrics["compile_check_runtime_sec"]) + (time.monotonic() - compile_t0),
            3,
        )
        item["compile_check"] = compile_detail
        if ok_compile:
            valid.append(item)
            print("  compile_check ok", flush=True)
        else:
            item["compile_error"] = compile_detail
            item["validation_error"] = compile_detail
            invalid.append(item)
            print(f"  compile_check failed: {compile_detail.splitlines()[0] if compile_detail else 'unknown'}", flush=True)
        if len(valid) >= variants:
            break
    return valid[:variants], invalid, metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "llm_semantic_mutations" / "mutations.jsonl")
    ap.add_argument("--trajectory-dir", type=Path, default=ROOT / "outputs" / "llm_semantic_mutations" / "trajectories")
    ap.add_argument("--instances", nargs="*", default=[])
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N selected input instances before applying --limit.",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument(
        "--samples",
        type=int,
        default=1,
        help=(
            "Number of LLM mutation-generation samples per instance before validation/filtering. "
            "When >1, samples share one repo exploration unless --no-shared-exploration is set."
        ),
    )
    ap.add_argument(
        "--temperatures",
        default="",
        help="Comma-separated temperatures to cycle across --samples, e.g. 0.4,0.7,1.0.",
    )
    ap.add_argument(
        "--no-shared-exploration",
        action="store_true",
        help="Disable one-time repo exploration for multi-sample generation; each sample gets tools.",
    )
    ap.add_argument(
        "--exploration-temperature",
        type=float,
        default=0.2,
        help="Temperature for the shared repo exploration step.",
    )
    ap.add_argument("--max-tool-steps", type=int, default=8)
    ap.add_argument("--repo-dir-template", default="/home/{project_name}")
    ap.add_argument("--image-namespace", default="dongqa930")
    ap.add_argument("--docker-network", default="", help="Docker network mode for mutator helper containers, e.g. host.")
    ap.add_argument("--http-proxy", default="", help="HTTP proxy to pass into Docker containers and git config.")
    ap.add_argument("--https-proxy", default="", help="HTTPS proxy to pass into Docker containers and git config.")
    ap.add_argument("--no-proxy", default="", help="NO_PROXY value to pass into Docker containers.")
    ap.add_argument("--tool-timeout", type=int, default=300)
    ap.add_argument("--apply-repair-rounds", type=int, default=2)
    ap.add_argument(
        "--skip-llm-compile-check",
        action="store_true",
        help="Skip compile/build validation after git apply --check.",
    )
    ap.add_argument(
        "--compile-cmd",
        default="",
        help="Command to run after applying a generated mutation. Empty means sanitized build_run.sh.",
    )
    ap.add_argument("--compile-timeout", type=int, default=1200)
    ap.add_argument(
        "--no-sanitize-build-run",
        action="store_true",
        help="Do not remove git checkout/reset/clean and standalone test command lines when compile check uses build_run.sh.",
    )
    ap.add_argument(
        "--skip-llm-judge",
        action="store_true",
        help="Skip the semantic quality judge and keep apply-valid LLM mutations.",
    )
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    if args.http_proxy:
        os.environ["BRATA_DOCKER_HTTP_PROXY"] = args.http_proxy
    if args.https_proxy:
        os.environ["BRATA_DOCKER_HTTPS_PROXY"] = args.https_proxy
    if args.no_proxy:
        os.environ["BRATA_DOCKER_NO_PROXY"] = args.no_proxy

    rows = _read_jsonl(args.input)
    selected = set(args.instances or [])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.trajectory_dir.mkdir(parents=True, exist_ok=True)
    if not args.append:
        args.out.write_text("", encoding="utf-8")

    processed = generated = failed = 0
    skipped_by_offset = 0
    total_runtime_sec = 0.0
    total_token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    with args.out.open("a", encoding="utf-8") as out_f:
        for row in rows:
            iid = str(row.get("instance_id") or "")
            if selected and iid not in selected:
                continue
            if args.offset and skipped_by_offset < args.offset:
                skipped_by_offset += 1
                continue
            if args.limit and processed >= args.limit:
                break
            processed += 1

            project = _project_name(row)
            base = str(row.get("issue_base_commit") or row.get("base_commit") or "").strip()
            image = _docker_image(row, args.image_namespace)
            container_repo = args.repo_dir_template.format(project_name=project)
            print(f"[{processed}] {iid}", flush=True)
            instance_t0 = time.monotonic()

            if not base or not image or not str(row.get("golden_patch") or "").strip():
                failed += 1
                print("  skip: missing base/image/golden_patch", flush=True)
                continue

            try:
                variants = max(1, args.variants)
                samples = max(1, args.samples)
                temperatures = _parse_temperatures(args.temperatures)
                raw: list[dict[str, Any]] = []
                trace: list[dict[str, Any]] = []
                final_texts: list[dict[str, Any]] = []
                repo_context: dict[str, Any] = {}
                exploration_trace: list[dict[str, Any]] = []
                exploration_text = ""
                invoke_metrics: dict[str, Any] = {
                    "runtime_sec": 0.0,
                    "llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                    "samples": [],
                    "shared_exploration": False,
                }
                use_shared_exploration = samples > 1 and not args.no_shared_exploration
                if use_shared_exploration:
                    print("  shared_exploration invoke", flush=True)
                    repo_context, exploration_trace, exploration_text, exploration_metrics = _invoke_repo_exploration(
                        row=row,
                        image=image,
                        container_repo=container_repo,
                        base_commit=base,
                        max_tool_steps=max(1, args.max_tool_steps),
                        tool_timeout=max(10, args.tool_timeout),
                        docker_network=args.docker_network,
                        temperature=args.exploration_temperature,
                    )
                    trace.append({
                        "step": "shared_exploration",
                        "role": "shared_exploration_boundary",
                        "temperature": args.exploration_temperature,
                    })
                    trace.extend(exploration_trace)
                    invoke_metrics["runtime_sec"] = round(
                        float(invoke_metrics["runtime_sec"]) + float(exploration_metrics.get("runtime_sec") or 0.0),
                        3,
                    )
                    add_token_usage(invoke_metrics["llm_token_usage"], exploration_metrics.get("llm_token_usage") or {})
                    invoke_metrics["shared_exploration"] = True
                    invoke_metrics["exploration"] = exploration_metrics
                for sample_idx in range(samples):
                    temperature = temperatures[sample_idx % len(temperatures)] if temperatures else None
                    print(
                        f"  sample={sample_idx + 1}/{samples} temperature="
                        f"{temperature if temperature is not None else 'env'}",
                        flush=True,
                    )
                    if use_shared_exploration:
                        sample_raw, sample_trace, sample_final_text, sample_metrics = _invoke_no_tool_generator(
                            row=row,
                            repo_context=repo_context,
                            variants=variants,
                            temperature=temperature,
                            sample_idx=sample_idx + 1,
                        )
                    else:
                        sample_raw, sample_trace, sample_final_text, sample_metrics = _invoke_agent(
                            row=row,
                            image=image,
                            container_repo=container_repo,
                            base_commit=base,
                            variants=variants,
                            max_tool_steps=max(1, args.max_tool_steps),
                            tool_timeout=max(10, args.tool_timeout),
                            docker_network=args.docker_network,
                            temperature=temperature,
                        )
                    raw.extend(sample_raw)
                    trace.append({
                        "step": f"sample_{sample_idx + 1}",
                        "role": "sample_boundary",
                        "temperature": temperature,
                        "n_raw_mutations": len(sample_raw),
                    })
                    trace.extend(sample_trace)
                    final_texts.append({
                        "sample": sample_idx + 1,
                        "temperature": temperature,
                        "final_text": sample_final_text,
                    })
                    invoke_metrics["runtime_sec"] = round(
                        float(invoke_metrics["runtime_sec"]) + float(sample_metrics.get("runtime_sec") or 0.0),
                        3,
                    )
                    add_token_usage(invoke_metrics["llm_token_usage"], sample_metrics.get("llm_token_usage") or {})
                    invoke_metrics["samples"].append(sample_metrics)
                valid_raw, invalid_raw, validate_metrics = _validate_llm_mutations(
                    row=row,
                    mutations=raw,
                    image=image,
                    container_repo=container_repo,
                    base_commit=base,
                    variants=variants,
                    trace=trace,
                    tool_timeout=max(10, args.tool_timeout),
                    repair_rounds=max(0, args.apply_repair_rounds),
                    compile_check=False,
                    compile_cmd=args.compile_cmd,
                    compile_timeout=max(10, args.compile_timeout),
                    sanitize_build_run=not args.no_sanitize_build_run,
                    repair_temperature=temperatures[-1] if temperatures else None,
                    docker_network=args.docker_network,
                )
                judge_metrics: dict[str, Any] = {
                    "runtime_sec": 0.0,
                    "llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                    "skipped": bool(args.skip_llm_judge),
                }
                rejected_by_judge: list[dict[str, Any]] = []
                if args.skip_llm_judge:
                    for item in valid_raw:
                        item["judge_decision"] = "skipped"
                    judged_valid = valid_raw
                else:
                    judged_valid, rejected_by_judge, judge_metrics = _judge_llm_mutations(row=row, mutations=valid_raw)
                compiled_valid, compile_invalid, compile_metrics = _compile_llm_mutations(
                    mutations=judged_valid,
                    image=image,
                    container_repo=container_repo,
                    base_commit=base,
                    compile_check=not args.skip_llm_compile_check,
                    compile_cmd=args.compile_cmd,
                    compile_timeout=max(10, args.compile_timeout),
                    sanitize_build_run=not args.no_sanitize_build_run,
                    variants=variants,
                    docker_network=args.docker_network,
                )
                validate_metrics["compile_check_runtime_sec"] = compile_metrics.get("compile_check_runtime_sec", 0.0)
                invalid_raw.extend(compile_invalid)
                if invalid_raw and len(compiled_valid) < variants:
                    compiled_valid, invalid_raw, repair_metrics = _repair_invalid_mutations(
                        row=row,
                        image=image,
                        container_repo=container_repo,
                        base_commit=base,
                        valid=compiled_valid,
                        invalid=invalid_raw,
                        variants=variants,
                        trace=trace,
                        tool_timeout=max(10, args.tool_timeout),
                        max_rounds=max(0, args.apply_repair_rounds),
                        compile_check=not args.skip_llm_compile_check,
                        compile_cmd=args.compile_cmd,
                        compile_timeout=max(10, args.compile_timeout),
                        sanitize_build_run=not args.no_sanitize_build_run,
                        docker_network=args.docker_network,
                        temperature=temperatures[-1] if temperatures else None,
                    )
                    validate_metrics["repair_runtime_sec"] = repair_metrics.get("runtime_sec", 0.0)
                    validate_metrics["repair_llm_token_usage"] = repair_metrics.get("llm_token_usage", {})
                rows_out = _normalize_mutations(row, compiled_valid, variants)
                final_text = final_texts[-1]["final_text"] if final_texts else ""
            except Exception as exc:  # noqa: BLE001
                failed += 1
                fail_doc = {"instance_id": iid, "error": str(exc)}
                if isinstance(exc, MutationGenerationError):
                    fail_doc["trace"] = exc.trace
                    fail_doc["final_text"] = exc.final_text
                (args.trajectory_dir / f"{_safe_name(iid)}.error.json").write_text(
                    json.dumps(fail_doc, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(f"  failed: {exc}", flush=True)
                continue

            instance_runtime_sec = round(time.monotonic() - instance_t0, 3)
            total_runtime_sec = round(total_runtime_sec + instance_runtime_sec, 3)
            token_usage = dict(invoke_metrics.get("llm_token_usage") or {})
            add_token_usage(token_usage, validate_metrics.get("repair_llm_token_usage") or {})
            add_token_usage(token_usage, judge_metrics.get("llm_token_usage") or {})
            add_token_usage(total_token_usage, token_usage)

            traj_doc = {
                "instance_id": iid,
                "runtime_sec": instance_runtime_sec,
                "invoke_runtime_sec": invoke_metrics.get("runtime_sec"),
                "materialize_apply_check_runtime_sec": validate_metrics.get("materialize_apply_check_runtime_sec"),
                "compile_check_runtime_sec": validate_metrics.get("compile_check_runtime_sec"),
                "repair_runtime_sec": validate_metrics.get("repair_runtime_sec"),
                "judge_runtime_sec": judge_metrics.get("runtime_sec"),
                "llm_token_usage": token_usage,
                "trace": trace,
                "final_text": final_text,
                "final_texts": final_texts,
                "shared_exploration": bool(invoke_metrics.get("shared_exploration")),
                "repo_context": repo_context,
                "exploration_text": exploration_text,
                "samples": samples,
                "temperatures": temperatures,
                "n_mutations": len(rows_out),
                "n_apply_invalid": len(invalid_raw),
                "n_compile_invalid": sum(1 for item in invalid_raw if item.get("compile_error")),
                "n_judge_rejected": len(rejected_by_judge),
                "judge_metrics": judge_metrics,
                "judge_rejected": rejected_by_judge,
                "apply_invalid": invalid_raw,
            }
            (args.trajectory_dir / f"{_safe_name(iid)}.json").write_text(
                json.dumps(traj_doc, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            for rec in rows_out:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
            generated += len(rows_out)
            print(f"  generated={len(rows_out)} runtime_sec={instance_runtime_sec} tokens={token_usage.get('total_tokens', 0)}", flush=True)

    summary = {
        "instances": processed,
        "generated": generated,
        "failed": failed,
        "offset": args.offset,
        "skipped_by_offset": skipped_by_offset,
        "runtime_sec": total_runtime_sec,
        "llm_token_usage": total_token_usage,
        "out": str(args.out),
    }
    (args.trajectory_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if failed == 0 or generated > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
