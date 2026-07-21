"""
Docker one-shot stage runner for single_pbt_agent (iterative validation on golden track).

Stages:
  apply_patch    – apply golden + harness patches; verify they apply cleanly
  build          – run build_cmd inside container_repo
  generate_corpus – run corpus_gen_cmd; generates brata_corpus/corpus.jsonl
  replay         – run replay_cmd; reads corpus, writes brata_results/case_results.jsonl

Each stage is a fresh `docker run --rm` with patches mounted at /brata_patches.
Used by single_pbt_agent for iterative validation. For one-shot differential evaluation,
use track_runner.run_golden_track / run_candidate_track instead.
"""
from __future__ import annotations

import re
import os
import shlex
import subprocess
from pathlib import Path
from typing import Literal

from .corpus_models import BRATA_CORPUS_REL, BRATA_PATCHES_MOUNT, BRATA_RESULTS_REL
from .docker_cleanup import run_docker_with_cleanup

Stage = Literal["apply_patch", "build", "generate_corpus", "replay"]


def _ensure_newline(s: str) -> str:
    """Patch files must end with a newline — strip() can silently corrupt hunk context lines."""
    if not s:
        return s
    return s if s.endswith("\n") else s + "\n"


def _sync_patches(patch_dir: Path, golden_patch: str, harness_patch: str) -> None:
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "golden.patch").write_text(_ensure_newline(golden_patch or ""), encoding="utf-8")
    (patch_dir / "harness.patch").write_text(_ensure_newline(harness_patch or ""), encoding="utf-8")


def _case_results_observation_step(container_repo: str) -> str:
    cr = shlex.quote(container_repo)
    results_file = f"{cr}/{BRATA_RESULTS_REL}"
    return (
        f"results_file={results_file}; "
        f"if [ ! -s \"$results_file\" ]; then "
        f"echo 'BRATA_RESULTS_MISSING: case_results.jsonl not found or empty at' \"$results_file\" >&2; exit 1; fi; "
        f"echo 'BRATA_CASE_RESULTS_LINE_COUNT='$(wc -l < \"$results_file\"); "
        f"echo 'BRATA_CASE_RESULTS_SAMPLE_BEGIN'; "
        f"head -n 20 \"$results_file\"; "
        f"echo 'BRATA_CASE_RESULTS_SAMPLE_END'; "
    )


def _use_fix_run() -> bool:
    return os.environ.get("BRATA_USE_FIX_RUN", "").strip().lower() in {"1", "true", "yes", "on"}


def _fix_run_repo_compat_inner() -> str:
    return (
        'if [ -f /home/fix_run.sh ] && grep -q "cd /home/rapidjson" /home/fix_run.sh; then '
        "  sed -i 's#^\\./unittest$#./bin/unittest#' /home/fix_run.sh; "
        "fi; "
    )


def _docker_run_base() -> list[str]:
    cmd = ["docker", "run", "--rm"]
    memory = os.environ.get("BRATA_DOCKER_MEMORY", "").strip()
    if memory:
        cmd += ["--memory", memory]
    cpus = os.environ.get("BRATA_DOCKER_CPUS", "").strip()
    if cpus:
        cmd += ["--cpus", cpus]
    network = os.environ.get("BRATA_DOCKER_NETWORK", "").strip()
    if network:
        cmd += ["--network", network]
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
    if re.fullmatch(r"\d{2,5}", http_proxy):
        http_proxy = f"http://127.0.0.1:{http_proxy}"
    if re.fullmatch(r"\d{2,5}", https_proxy):
        https_proxy = f"http://127.0.0.1:{https_proxy}"
    if http_proxy:
        cmd += ["-e", f"HTTP_PROXY={http_proxy}", "-e", f"http_proxy={http_proxy}"]
    if https_proxy:
        cmd += ["-e", f"HTTPS_PROXY={https_proxy}", "-e", f"https_proxy={https_proxy}"]
    if no_proxy:
        cmd += ["-e", f"NO_PROXY={no_proxy}", "-e", f"no_proxy={no_proxy}"]
    return cmd


def _proxy_bootstrap() -> str:
    return (
        'HTTP_PROXY_EFFECTIVE="${HTTP_PROXY:-${http_proxy:-}}"; '
        'HTTPS_PROXY_EFFECTIVE="${HTTPS_PROXY:-${https_proxy:-$HTTP_PROXY_EFFECTIVE}}"; '
        'if [ -n "$HTTP_PROXY_EFFECTIVE" ]; then git config --global http.proxy "$HTTP_PROXY_EFFECTIVE"; fi; '
        'if [ -n "$HTTPS_PROXY_EFFECTIVE" ]; then git config --global https.proxy "$HTTPS_PROXY_EFFECTIVE"; fi; '
    )


def _apply_inner(container_repo: str) -> str:
    cr = shlex.quote(container_repo)
    return (
        f"set -euo pipefail; cd {cr}; "
        f"{_proxy_bootstrap()}"
        f"for p in {BRATA_PATCHES_MOUNT}/golden.patch {BRATA_PATCHES_MOUNT}/harness.patch; do "
        '  if [ -f "$p" ] && [ -s "$p" ]; then '
        "    git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn \"$p\" || exit 2; "
        "  fi; "
        "done; "
        "echo brata_apply_ok"
    )


def _fix_run_prepare_inner() -> str:
    return (
        "set -euo pipefail; "
        f"{_proxy_bootstrap()}"
        "rm -f /home/fix.patch /home/test.patch; "
        f'if [ -f {BRATA_PATCHES_MOUNT}/golden.patch ] && [ -s {BRATA_PATCHES_MOUNT}/golden.patch ]; then '
        f'  cp {BRATA_PATCHES_MOUNT}/golden.patch /home/fix.patch; '
        "fi; "
        f'if [ -f {BRATA_PATCHES_MOUNT}/harness.patch ] && [ -s {BRATA_PATCHES_MOUNT}/harness.patch ]; then '
        f'  cp {BRATA_PATCHES_MOUNT}/harness.patch /home/test.patch; '
        "fi; "
        'if [ ! -f /home/fix_run.sh ]; then echo "BRATA_FIX_RUN_MISSING" >&2; exit 3; fi; '
        f"{_fix_run_repo_compat_inner()}"
        "bash /home/fix_run.sh; "
        "echo brata_apply_ok"
    )


def docker_cat_repo_file(
    *,
    image: str,
    container_repo: str,
    rel_path: str,
    golden_patch: str = "",
    patch_dir: Path | None = None,
    timeout: int = 120,
) -> tuple[int, str, str]:
    """
    Read ``rel_path`` (repo-relative) inside ``container_repo`` in a one-shot docker run.

    If ``golden_patch`` is non-empty it is applied before cat so reads match the
    golden-applied baseline (same as single_pbt_agent workspace).
    ``patch_dir`` is required when ``golden_patch`` is non-empty.
    """
    rel = rel_path.replace("\\", "/").strip().lstrip("/")
    full = f"{container_repo.rstrip('/')}/{rel}"
    raw_gp = golden_patch or ""
    if raw_gp and not raw_gp.endswith("\n"):
        raw_gp += "\n"
    gp = raw_gp.strip()  # only for truthiness check
    if gp:
        if patch_dir is None:
            return 2, "", "docker_cat_repo_file: patch_dir required when golden_patch is non-empty"
        patch_dir = patch_dir.resolve()
        patch_dir.mkdir(parents=True, exist_ok=True)
        (patch_dir / "golden.patch").write_text(raw_gp, encoding="utf-8")
        vol = f"{patch_dir}:{BRATA_PATCHES_MOUNT}:ro"
        cr = shlex.quote(container_repo.strip())
        inner = (
            f"set -euo pipefail; cd {cr}; "
            f"{_proxy_bootstrap()}"
            f"git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn "
            f"{BRATA_PATCHES_MOUNT}/golden.patch || exit 3; "
            f"cat {shlex.quote(full)}"
        )
        cmd = [*_docker_run_base(), "-v", vol, image, "bash", "-lc", inner]
    else:
        inner = f"cat {shlex.quote(full)}"
        cmd = [*_docker_run_base(), image, "bash", "-lc", inner]
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return 124, out, err + "\n[timeout]"


def docker_list_repo_dir(
    *,
    image: str,
    container_repo: str,
    rel_dir: str = "",
    max_depth: int = 3,
    timeout: int = 30,
) -> tuple[int, str, str]:
    """
    List files under ``rel_dir`` (repo-relative, default = repo root) up to ``max_depth``.
    Returns (exit_code, stdout, stderr).
    Uses `find` to produce a compact tree.
    """
    rel = rel_dir.replace("\\", "/").strip().strip("/")
    target = f"./{rel}" if rel else "."
    inner = (
        f"cd {shlex.quote(container_repo.rstrip('/'))}; "
        f"{_proxy_bootstrap()}"
        f"find {shlex.quote(target)} -maxdepth {max_depth} "
        r"! -path '*/.git/*' ! -name '*.o' ! -name '*.a' ! -name '*.so' "
        r"! -name '*.pyc' "
        r"| sed 's#^\./##' | sed '/^$/d' | sort | head -300"
    )
    cmd = [*_docker_run_base(), image, "bash", "-lc", inner]
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "[timeout]"


def run_docker_stage(
    *,
    image: str,
    container_repo: str,
    patch_dir: Path,
    golden_patch: str,
    harness_patch: str,
    stage: Stage,
    build_cmd: str,
    corpus_gen_cmd: str = "",
    replay_cmd: str = "",
    pre_install_cmd: str = "",
    timeout: int,
) -> tuple[int, str, str]:
    """
    Run one validation stage inside ``docker run --rm`` with patches mounted at /brata_patches.

    apply_patch    – verify golden + harness patches apply cleanly
    build          – run build_cmd (patches already applied by convention of harness stage)
    generate_corpus – run corpus_gen_cmd; creates brata_corpus/corpus.jsonl
    replay         – run replay_cmd; reads corpus, writes brata_results/case_results.jsonl
    """
    _sync_patches(patch_dir, golden_patch, harness_patch)
    patch_dir = patch_dir.resolve()
    vol = f"{patch_dir}:{BRATA_PATCHES_MOUNT}:ro"
    cr = shlex.quote(container_repo)

    pre_install_step = f"{pre_install_cmd.strip()}; " if pre_install_cmd.strip() else ""

    if stage == "apply_patch":
        inner = _fix_run_prepare_inner() if _use_fix_run() else _apply_inner(container_repo)
    elif stage == "build":
        raw = build_cmd.strip()
        ok, reason = validate_harness_command_snippet(raw)
        if not ok:
            return 126, "", reason
        if _use_fix_run():
            inner = (
                f"set -euo pipefail; {pre_install_step}{_fix_run_prepare_inner()}; cd {cr}; {raw}"
                if raw
                else f"set -euo pipefail; {pre_install_step}{_fix_run_prepare_inner()}; echo brata_build_noop"
            )
        else:
            inner = (
                f"set -euo pipefail; {pre_install_step}{_apply_inner(container_repo)}; cd {cr}; {raw}"
                if raw
                else f"cd {cr} && echo brata_build_noop"
            )
    elif stage == "generate_corpus":
        raw = corpus_gen_cmd.strip()
        if not raw:
            return 127, "", "generate_corpus: empty corpus_gen_cmd"
        build_raw = build_cmd.strip()
        for role, snippet in (("build_cmd", build_raw), ("corpus_cmd", raw)):
            ok, reason = validate_harness_command_snippet(snippet)
            if not ok:
                return 126, "", f"{role}: {reason}"
        corpus_file = f"{cr}/brata_corpus/corpus.jsonl"
        if _use_fix_run():
            build_step = f"cd {cr}; {build_raw}; " if build_raw else ""
            inner = (
                f"set -euo pipefail; {pre_install_step}{_fix_run_prepare_inner()}; "
                f"{build_step}"
                f"cd {cr}; mkdir -p brata_corpus brata_results; {raw}; "
                f"if [ ! -s {corpus_file} ]; then "
                f"echo 'BRATA_CORPUS_MISSING: corpus.jsonl not found or empty at {corpus_file}' >&2; exit 1; fi"
            )
        else:
            build_step = f"cd {cr}; {build_raw}; " if build_raw else ""
            inner = (
                f"set -euo pipefail; {pre_install_step}{_apply_inner(container_repo)}; "
                f"{build_step}"
                f"cd {cr}; mkdir -p brata_corpus brata_results; {raw}; "
                f"if [ ! -s {corpus_file} ]; then "
                f"echo 'BRATA_CORPUS_MISSING: corpus.jsonl not found or empty at {corpus_file}' >&2; exit 1; fi"
            )
    elif stage == "replay":
        raw = replay_cmd.strip()
        if not raw:
            return 127, "", "replay: empty replay_cmd"
        build_raw = build_cmd.strip()
        for role, snippet in (("build_cmd", build_raw), ("corpus_cmd", corpus_gen_cmd.strip()), ("replay_cmd", raw)):
            ok, reason = validate_harness_command_snippet(snippet)
            if not ok:
                return 126, "", f"{role}: {reason}"
        corpus_file = f"{cr}/brata_corpus/corpus.jsonl"
        results_step = _case_results_observation_step(container_repo)
        if _use_fix_run():
            build_step = f"cd {cr}; {build_raw}; " if build_raw else ""
            corpus_step = (
                f"cd {cr}; mkdir -p brata_corpus brata_results; {corpus_gen_cmd.strip()}; "
                f"if [ ! -s {corpus_file} ]; then "
                f"echo 'BRATA_CORPUS_MISSING: corpus.jsonl not found or empty at {corpus_file}' >&2; exit 1; fi; "
            ) if corpus_gen_cmd.strip() else f"cd {cr}; mkdir -p brata_corpus brata_results; "
            inner = (
                f"set -euo pipefail; {pre_install_step}{_fix_run_prepare_inner()}; "
                f"{build_step}"
                f"{corpus_step}"
                f"cd {cr}; {raw}; {results_step}"
            )
        else:
            build_step = f"cd {cr}; {build_raw}; " if build_raw else ""
            corpus_step = (
                f"cd {cr}; mkdir -p brata_corpus brata_results; {corpus_gen_cmd.strip()}; "
                f"if [ ! -s {corpus_file} ]; then "
                f"echo 'BRATA_CORPUS_MISSING: corpus.jsonl not found or empty at {corpus_file}' >&2; exit 1; fi; "
            ) if corpus_gen_cmd.strip() else f"cd {cr}; mkdir -p brata_corpus brata_results; "
            inner = (
                f"set -euo pipefail; {pre_install_step}{_apply_inner(container_repo)}; "
                f"{build_step}"
                f"{corpus_step}"
                f"cd {cr}; {raw}; {results_step}"
            )
    else:
        raise ValueError(f"Unknown stage: {stage!r}")

    cmd = [*_docker_run_base(), "-v", vol, image, "bash", "-lc", inner]
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return 124, out, err + "\n[timeout]"


FORBIDDEN_BUILD = re.compile(
    r"(curl|wget)\s+[^\n]*\|\s*(ba)?sh|;\s*rm\s+-rf\s+/",
    re.IGNORECASE,
)

FULL_REGRESSION_COMMANDS = [
    (re.compile(r"(^|[;&|]\s*)ctest(\s|$)", re.IGNORECASE), "ctest"),
    (re.compile(r"(^|[;&|]\s*)(bash\s+)?\.?/?.*build_run\.sh(\s|$)", re.IGNORECASE), "build_run.sh"),
    (re.compile(r"(^|[;&|]\s*)(make|ninja)\s+([^;&|]*\s)?(test|check)(\s|$)", re.IGNORECASE), "make/ninja test/check"),
    (re.compile(r"(^|[;&|]\s*)pytest(\s|$)", re.IGNORECASE), "pytest"),
    (re.compile(r"(^|[;&|]\s*)cargo\s+test(\s|$)", re.IGNORECASE), "cargo test"),
    (re.compile(r"(^|[;&|]\s*)go\s+test\s+\./\.\.\.(\s|$)", re.IGNORECASE), "go test ./..."),
]


def validate_harness_command_snippet(snippet: str) -> tuple[bool, str]:
    """Reject commands that run the repository's existing regression suite.

    PBT harness validation should compile and run only the newly added BRATA
    corpus/replay harness. The original regression suite has already been
    checked before strengthening and is too expensive to rerun inside every
    Agent attempt.
    """
    text = snippet or ""
    for pattern, label in FULL_REGRESSION_COMMANDS:
        if pattern.search(text):
            return (
                False,
                f"Rejected: replay_spec command runs full regression suite via {label}. "
                "Use a targeted BRATA harness build/replay command instead.",
            )
    return True, ""


# ---------------------------------------------------------------------------
# Weak mutation testing: auto-generate a patch mutation and check if the
# harness detects behavioral differences.
# ---------------------------------------------------------------------------

# Mutation rules: (description, regex_pattern, replacement)
# Applied to added lines (+) of the golden patch, in priority order.
#
# Safety constraints for bare < and > matching:
#   - Exclude -> (pointer dereference):  lookbehind (?<!-)
#   - Exclude << / >> (shift/stream):    lookahead  (?![<>])
#   - Exclude <= / >= (handled separately): lookahead (?![=])
#   - Exclude ->, ==, !=, etc.:          lookbehind (?<![=!<>-])
#   Safe bare-< pattern: (?<![=!<>-])<(?![<=])
#   Safe bare-> pattern: (?<![=!<>-])>(?![>=])
_DEDUPED_MUTATION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    # Priority 1: <= / >= are always unambiguous comparison operators
    ("flip <= to >",              re.compile(r"<="),                             ">"),
    ("flip >= to <",              re.compile(r">="),                             "<"),
    # Priority 2: bare < > used as comparison (exclude ->, <<, >>, <=, >=)
    ("flip < to >",               re.compile(r"(?<![=!<>-])<(?![<=])"),         ">"),
    ("flip > to <",               re.compile(r"(?<![=!<>-])>(?![>=])"),         "<"),
    # Priority 3: isEmpty / empty negation — negate the full if-condition via backreference
    # e.g. "if (geom->isEmpty())" → "if (!geom->isEmpty())"
    ("negate ->isEmpty() guard",  re.compile(r"if \((\w+)->isEmpty\(\)\)"),      r"if (!\1->isEmpty())"),
    ("negate .isEmpty() guard",   re.compile(r"if \((\w+)\.isEmpty\(\)\)"),      r"if (!\1.isEmpty())"),
    ("negate ->empty() guard",    re.compile(r"if \((\w+)->empty\(\)\)"),        r"if (!\1->empty())"),
    ("negate .empty() guard",     re.compile(r"if \((\w+)\.empty\(\)\)"),        r"if (!\1.empty())"),
    # Priority 4: boolean return flips
    ("return true → false",       re.compile(r"\breturn\s+true\b"),              "return false"),
    ("return false → true",       re.compile(r"\breturn\s+false\b"),             "return true"),
    # Priority 5: equality operators and common null checks
    ("negate == to !=",           re.compile(r"(?<![=!<>])==(?![=])"),           "!="),
    ("negate != to ==",           re.compile(r"(?<![=!<>])!=(?![=])"),           "=="),
    ("nullptr != to ==",          re.compile(r"\b([A-Za-z_]\w*)\s*!=\s*nullptr\b"), r"\1 == nullptr"),
    ("nullptr == to !=",          re.compile(r"\b([A-Za-z_]\w*)\s*==\s*nullptr\b"), r"\1 != nullptr"),
    ("NULL != to ==",             re.compile(r"\b([A-Za-z_]\w*)\s*!=\s*NULL\b"), r"\1 == NULL"),
    ("NULL == to !=",             re.compile(r"\b([A-Za-z_]\w*)\s*==\s*NULL\b"), r"\1 != NULL"),
    # Priority 6: boolean composition and common guard inversions
    ("&& to ||",                  re.compile(r"&&"),                             "||"),
    ("|| to &&",                  re.compile(r"\|\|"),                           "&&"),
    ("if expr == nullptr to !=",   re.compile(r"\bif\s*\(([^;\n()]+)\s*==\s*nullptr\)"), r"if (\1 != nullptr)"),
    ("if expr != nullptr to ==",   re.compile(r"\bif\s*\(([^;\n()]+)\s*!=\s*nullptr\)"), r"if (\1 == nullptr)"),
    ("if expr == NULL to !=",      re.compile(r"\bif\s*\(([^;\n()]+)\s*==\s*NULL\)"), r"if (\1 != NULL)"),
    ("if expr != NULL to ==",      re.compile(r"\bif\s*\(([^;\n()]+)\s*!=\s*NULL\)"), r"if (\1 == NULL)"),
    ("if .empty() guard negate",   re.compile(r"\bif\s*\(([^;\n]*?(?:->|\.)empty\(\))\)"), r"if (!\1)"),
    ("if .size() == 0 to !=",      re.compile(r"\bif\s*\(([^;\n]*?(?:->|\.)size\(\))\s*==\s*0\)"), r"if (\1 != 0)"),
    ("if .size() != 0 to ==",      re.compile(r"\bif\s*\(([^;\n]*?(?:->|\.)size\(\))\s*!=\s*0\)"), r"if (\1 == 0)"),
    ("if .size() > 0 to ==",       re.compile(r"\bif\s*\(([^;\n]*?(?:->|\.)size\(\))\s*>\s*0\)"), r"if (\1 == 0)"),
    # Priority 7: simple condition negations
    ("if name to !name",          re.compile(r"\bif \(([A-Za-z_]\w*)\)"),        r"if (!\1)"),
    ("if !name to name",          re.compile(r"\bif \(!([A-Za-z_]\w*)\)"),       r"if (\1)"),
    ("if condition negate",        re.compile(r"\bif\s*\(([^;\n{}]+)\)"),         r"if (!(\1))"),
    ("while condition negate",     re.compile(r"\bwhile\s*\(([^;\n{}]+)\)"),      r"while (!(\1))"),
    # Priority 8: common numeric/loop/action mistakes
    ("return 0 to 1",             re.compile(r"\breturn\s+0\s*;"),               "return 1;"),
    ("return 1 to 0",             re.compile(r"\breturn\s+1\s*;"),               "return 0;"),
    ("continue to break",         re.compile(r"\bcontinue\s*;"),                 "break;"),
    ("break to continue",         re.compile(r"\bbreak\s*;"),                    "continue;"),
    ("++ to --",                   re.compile(r"(?<!\+)\+\+(?!\+)"),             "--"),
    ("-- to ++",                   re.compile(r"(?<!-)\-\-(?!-)"),               "++"),
    ("+= to -=",                   re.compile(r"\+="),                            "-="),
    ("-= to +=",                   re.compile(r"-="),                             "+="),
    ("std::min to std::max",      re.compile(r"\bstd::min\b"),                   "std::max"),
    ("std::max to std::min",      re.compile(r"\bstd::max\b"),                   "std::min"),
    ("min( to max(",              re.compile(r"\bmin\s*\("),                     "max("),
    ("max( to min(",              re.compile(r"\bmax\s*\("),                     "min("),
    ("front() to back()",          re.compile(r"\.front\(\)"),                    ".back()"),
    ("back() to front()",          re.compile(r"\.back\(\)"),                     ".front()"),
    ("begin() to end()",           re.compile(r"\.begin\(\)"),                    ".end()"),
    ("end() to begin()",           re.compile(r"\.end\(\)"),                      ".begin()"),
    ("lower_bound to upper_bound", re.compile(r"\blower_bound\b"),                "upper_bound"),
    ("upper_bound to lower_bound", re.compile(r"\bupper_bound\b"),                "lower_bound"),
    ("std::floor to std::ceil",    re.compile(r"\bstd::floor\b"),                 "std::ceil"),
    ("std::ceil to std::floor",    re.compile(r"\bstd::ceil\b"),                  "std::floor"),
    ("floor( to ceil(",            re.compile(r"\bfloor\s*\("),                   "ceil("),
    ("ceil( to floor(",            re.compile(r"\bceil\s*\("),                    "floor("),
    # Priority 9: off-by-one constants near explicit added logic
    ("+ 1 to - 1",                re.compile(r"\+\s*1\b"),                       "- 1"),
    ("- 1 to + 1",                re.compile(r"-\s*1\b"),                        "+ 1"),
    ("-1 to 0",                   re.compile(r"(?<![\w.])-1(?![\w.])"),           "0"),
    ("int 0 to 1",                re.compile(r"(?<![\w.])0(?![\w.])"),            "1"),
    ("int 1 to 0",                re.compile(r"(?<![\w.])1(?![\w.])"),            "0"),
    ("0.0 to 1.0",                re.compile(r"\b0\.0\b"),                       "1.0"),
    ("1.0 to 0.0",                re.compile(r"\b1\.0\b"),                       "0.0"),
    ("empty string to x",          re.compile(r'""'),                              '"x"'),
]


def _find_partial_revert_mutations(golden_patch: str) -> list[tuple[str, str]]:
    """
    Generate hunk-aware mutants by replacing one added line with the nearest removed
    line from the same hunk. This catches semantic fixes like constant -> variable,
    const removal, or old API -> new API where regex operator rules have no target.
    """
    lines = golden_patch.splitlines()
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    removed_queue: list[tuple[int, str]] = []

    for i, raw_line in enumerate(lines):
        if raw_line.startswith("diff --git ") or raw_line.startswith("@@"):
            removed_queue = []
            continue
        if raw_line.startswith("---") or raw_line.startswith("+++"):
            continue
        if raw_line.startswith("-"):
            removed_queue.append((i, raw_line[1:]))
            continue
        if not raw_line.startswith("+"):
            continue
        if not removed_queue:
            continue
        old_idx, old_code = removed_queue.pop(0)
        new_code = raw_line[1:]
        if old_code == new_code or old_code.strip() == new_code.strip():
            continue
        mutated_lines = lines[:i] + ["+" + old_code] + lines[i + 1:]
        text = "\n".join(mutated_lines) + "\n"
        if text in seen or text == _ensure_newline(golden_patch):
            continue
        seen.add(text)
        selected.append((f"rule:partial revert hunk line (-L{old_idx + 1} -> +L{i + 1})", text))

    return selected


def find_rule_based_mutations(
    golden_patch: str,
    *,
    min_total: int = 5,
    per_rule_max: int = 2,
) -> list[tuple[str, str]]:
    """
    Enumerate weak mutations by applying built-in regex rules to *added* lines (+) only.

    Policy (when the patch allows it):
    - Each rule category that matches contributes at least one variant.
    - At most ``per_rule_max`` variants per rule (distinct lines / distinct outcomes).
    - Prefer reaching ``min_total`` distinct mutated patches by taking second hits
      from rules that have multiple matching lines.

    Returns (description, mutated_patch_text) pairs; each mutated patch is a full
    unified-diff string like ``golden_patch`` with one changed added line.
    """
    if not (golden_patch or "").strip():
        return []

    lines = golden_patch.splitlines()
    seen: set[str] = set()
    selected: list[tuple[str, str]] = []

    for desc, text in _find_partial_revert_mutations(golden_patch):
        if text in seen or text == _ensure_newline(golden_patch):
            continue
        seen.add(text)
        selected.append((desc, text))

    rule_hits: list[tuple[str, re.Pattern[str], str, list[int]]] = []
    for desc, pat, repl in _DEDUPED_MUTATION_RULES:
        hits: list[int] = []
        for i, raw_line in enumerate(lines):
            if not raw_line.startswith("+") or raw_line.startswith("+++"):
                continue
            code_part = raw_line[1:]
            if not pat.search(code_part):
                continue
            mutated_code = pat.sub(repl, code_part, count=1)
            if mutated_code == code_part:
                continue
            hits.append(i)
        rule_hits.append((desc, pat, repl, hits))

    def _push(desc: str, line_no: int, pat: re.Pattern[str], repl: str) -> None:
        raw_line = lines[line_no]
        code_part = raw_line[1:]
        mutated_code = pat.sub(repl, code_part, count=1)
        if mutated_code == code_part:
            return
        mutated_lines = lines[:line_no] + ["+" + mutated_code] + lines[line_no + 1:]
        text = "\n".join(mutated_lines) + "\n"
        if text in seen or text == _ensure_newline(golden_patch):
            return
        seen.add(text)
        selected.append((f"rule:{desc} (+L{line_no + 1})", text))

    # Phase 1: one variant per rule category that can hit (priority order).
    for desc, pat, repl, hits in rule_hits:
        if not hits:
            continue
        _push(desc, hits[0], pat, repl)

    # Phase 2: second hit per rule (still capped at per_rule_max), until min_total.
    if len(selected) < min_total:
        for desc, pat, repl, hits in rule_hits:
            if len(selected) >= min_total:
                break
            if len(hits) >= 2 and per_rule_max >= 2:
                _push(desc, hits[1], pat, repl)

    return selected


def find_golden_patch_mutation(golden_patch: str) -> tuple[str, str] | None:
    """
    Scan the *added* lines (+) of golden_patch for the first applicable mutation rule.

    Returns (description, mutated_patch_text) or None if no mutation point is found.
    The mutated patch is a valid unified-diff string with the same header/context lines
    but one logical change in the added content.
    """
    lines = golden_patch.splitlines()
    for desc, pat, repl in _DEDUPED_MUTATION_RULES:
        for i, raw_line in enumerate(lines):
            if not raw_line.startswith("+") or raw_line.startswith("+++"):
                continue
            code_part = raw_line[1:]  # strip leading '+'
            if pat.search(code_part):
                mutated_code = pat.sub(repl, code_part, count=1)
                if mutated_code == code_part:
                    continue  # no actual change
                mutated_lines = lines[:i] + ["+" + mutated_code] + lines[i + 1:]
                return (desc, "\n".join(mutated_lines) + "\n")
    return None


def run_docker_mutation_check(
    *,
    image: str,
    container_repo: str,
    patch_dir: Path,
    golden_patch: str,
    mutated_golden_patch: str,
    harness_patch: str,
    build_cmd: str,
    corpus_gen_cmd: str = "",
    replay_cmd: str = "",
    pre_install_cmd: str = "",
    timeout: int,
) -> tuple[bool, str, str]:
    """
    Run the full pipeline (build → corpus → replay) twice — once with the original
    golden patch, once with the mutated patch — and compare case_results.jsonl.

    Returns (detected, golden_results_content, mutated_results_content).
      detected=True  → harness produced different case_results → good discriminating power
      detected=False → case_results identical → harness is insensitive to this mutation
    """
    import tempfile

    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = patch_dir.resolve()
    hp = _ensure_newline(harness_patch or "")
    cr = shlex.quote(container_repo)
    corpus_file = f"{cr}/brata_corpus/corpus.jsonl"
    results_file = f"{cr}/brata_results/case_results.jsonl"

    pre_install_step = f"{pre_install_cmd.strip()}; " if pre_install_cmd.strip() else ""
    build_step = f"cd {cr}; {build_cmd.strip()}; " if build_cmd.strip() else ""
    corpus_step = (
        f"cd {cr}; mkdir -p brata_corpus brata_results; {corpus_gen_cmd.strip()}; "
        f"if [ ! -s {corpus_file} ]; then echo BRATA_CORPUS_MISSING >&2; exit 1; fi; "
    ) if corpus_gen_cmd.strip() else f"cd {cr}; mkdir -p brata_corpus brata_results; "

    def _run_track(patch_text: str) -> str:
        """Run build+corpus+replay with given patch; return case_results.jsonl content or ''."""
        with tempfile.TemporaryDirectory(prefix="brata_mut_") as tmpd:
            pd = Path(tmpd)
            (pd / "golden.patch").write_text(_ensure_newline(patch_text), encoding="utf-8")
            (pd / "harness.patch").write_text(hp, encoding="utf-8")
            vol = f"{pd}:{BRATA_PATCHES_MOUNT}:ro"

            inner = (
                f"set -euo pipefail; {pre_install_step}{_apply_inner(container_repo)}; "
                f"{build_step}"
                f"{corpus_step}"
                f"cd {cr}; {replay_cmd.strip()}; "
                f"cat {results_file} 2>/dev/null || echo ''"
            )
            cmd = [*_docker_run_base(), "-v", vol, image, "bash", "-lc", inner]
            try:
                proc = run_docker_with_cleanup(cmd, capture_output=True, text=True, timeout=timeout)
                return proc.stdout if proc.returncode == 0 else ""
            except subprocess.TimeoutExpired:
                return ""

    golden_out = _run_track(golden_patch)
    mutated_out = _run_track(mutated_golden_patch)

    detected = bool(golden_out and mutated_out and golden_out != mutated_out)
    return detected, golden_out, mutated_out


def validate_build_snippet(snippet: str) -> tuple[bool, str]:
    if FORBIDDEN_BUILD.search(snippet):
        return False, "Rejected: forbidden pattern in build snippet (curl|wget pipe sh, dangerous rm)."
    return validate_harness_command_snippet(snippet)
