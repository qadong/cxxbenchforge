"""
One-shot track runners for the differential evaluation pipeline.

Golden track  : apply golden_patch + harness_patch → build → generate corpus → replay
Candidate track: apply candidate_patch + harness_patch → build → inject corpus → replay

Both tracks run in a **fresh ephemeral container** with ``docker run --rm``.
Host *work_dir* is mounted at ``BRATA_WORK_MOUNT`` so corpus / case_results are
copied out before the container exits.
"""
from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .corpus_models import (
    BRATA_INPUT_MOUNT,
    BRATA_PATCHES_MOUNT,
    BRATA_RESULTS_REL,
    BRATA_WORK_MOUNT,
    CaseResult,
    load_case_results,
    validate_case_results_file,
)
from .docker_cleanup import run_docker_with_cleanup

_LOG = logging.getLogger("pbt_agent.track_runner")

# ---------------------------------------------------------------------------
# TrackResult
# ---------------------------------------------------------------------------

FAILURE_STAGES = frozenset(
    {"patch_apply", "candidate_build", "harness_build", "corpus_gen", "replay", "docker_cp", "unknown"}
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


def _use_fix_run() -> bool:
    return os.environ.get("BRATA_USE_FIX_RUN", "").strip().lower() in {"1", "true", "yes", "on"}


def _fix_run_repo_compat_lines() -> list[str]:
    return [
        'if [ -f /home/fix_run.sh ] && grep -q "cd /home/rapidjson" /home/fix_run.sh; then',
        "  sed -i 's#^\\./unittest$#./bin/unittest#' /home/fix_run.sh",
        "fi",
    ]


@dataclass
class TrackResult:
    track: str                              # "golden" | "candidate"
    success: bool = False
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    case_results: list[CaseResult] = field(default_factory=list)
    corpus_path: Path | None = None         # only set for golden track
    case_results_path: Path | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "success": self.success,
            "exit_code": self.exit_code,
            "stdout_tail": self.stdout[-4000:] if self.stdout else "",
            "stderr_tail": self.stderr[-4000:] if self.stderr else "",
            "n_case_results": len(self.case_results),
            "failure_stage": self.failure_stage,
            "failure_reason": (self.failure_reason or "")[:2000],
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_newline(s: str) -> str:
    """Patch files must end with a newline — strip() can silently corrupt hunk context lines."""
    if not s:
        return s
    return s if s.endswith("\n") else s + "\n"


def _write_patches(patch_dir: Path, **patches: str) -> None:
    patch_dir.mkdir(parents=True, exist_ok=True)
    for name, content in patches.items():
        (patch_dir / name).write_text(_ensure_newline(content or ""), encoding="utf-8")


def _run_docker(
    cmd: list[str],
    timeout: int,
) -> tuple[int, str, str]:
    try:
        proc = run_docker_with_cleanup(cmd, capture_output=True, text=False, timeout=timeout)
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = (e.stderr or b"").decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return 124, out, err + "\n[timeout]"


def _build_apply_inner(container_repo: str, *patch_names: str) -> str:
    """Return shell fragment that applies named patches from /brata_patches/."""
    cr = shlex.quote(container_repo)
    lines = [f"cd {cr}", _proxy_bootstrap()]
    for name in patch_names:
        lines.append(
            f'if [ -f {BRATA_PATCHES_MOUNT}/{name} ] && [ -s {BRATA_PATCHES_MOUNT}/{name} ]; then '
            f'  git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn '
            f'{BRATA_PATCHES_MOUNT}/{name} || {{ echo "BRATA_APPLY_FAIL:{name}" >&2; exit 2; }}; '
            f'fi'
        )
    return "\n".join(lines)


def _build_fix_run_inner(*, fix_patch_name: str, test_patch_name: str) -> str:
    lines = [_proxy_bootstrap()]
    lines.append("rm -f /home/fix.patch /home/test.patch")
    lines.append(
        f'if [ -f {BRATA_PATCHES_MOUNT}/{fix_patch_name} ] && [ -s {BRATA_PATCHES_MOUNT}/{fix_patch_name} ]; then '
        f'  cp {BRATA_PATCHES_MOUNT}/{fix_patch_name} /home/fix.patch; '
        f'fi'
    )
    lines.append(
        f'if [ -f {BRATA_PATCHES_MOUNT}/{test_patch_name} ] && [ -s {BRATA_PATCHES_MOUNT}/{test_patch_name} ]; then '
        f'  cp {BRATA_PATCHES_MOUNT}/{test_patch_name} /home/test.patch; '
        f'fi'
    )
    lines.append('if [ ! -f /home/fix_run.sh ]; then echo "BRATA_FIX_RUN_MISSING" >&2; exit 3; fi')
    lines.extend(_fix_run_repo_compat_lines())
    lines.append("bash /home/fix_run.sh")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Golden track
# ---------------------------------------------------------------------------

def run_golden_track(
    *,
    image: str,
    container_repo: str,
    golden_patch: str,
    harness_patch: str,
    build_cmd: str,
    corpus_gen_cmd: str,
    replay_cmd: str,
    pre_install_cmd: str = "",
    work_dir: Path,
    timeout: int = 600,
) -> TrackResult:
    """
    Run the full golden track in a fresh container:
      (pre_install_cmd) → apply golden_patch + harness_patch → build → generate corpus → replay
    Exports corpus + case_results to *work_dir* via ``BRATA_WORK_MOUNT`` bind mount (``docker run --rm``).
    """
    patch_dir = work_dir / "patches_golden"
    _write_patches(patch_dir, **{"golden.patch": golden_patch, "harness.patch": harness_patch})

    cr = shlex.quote(container_repo)
    results_rel = BRATA_RESULTS_REL
    wm = BRATA_WORK_MOUNT

    pre_install_step = f"{pre_install_cmd.strip()}\n" if pre_install_cmd.strip() else ""
    corpus_file = f"{container_repo}/brata_corpus/corpus.jsonl"
    results_abs = f"{container_repo}/{results_rel}"
    prepare_step = (
        _build_fix_run_inner(fix_patch_name="golden.patch", test_patch_name="harness.patch")
        if _use_fix_run()
        else _build_apply_inner(container_repo, "golden.patch", "harness.patch")
    )
    inner = f"""\
set -euo pipefail

{pre_install_step}{prepare_step}

echo "BRATA_APPLY_OK"
cd {cr}
{build_cmd.strip() or 'echo brata_build_noop'}
echo "BRATA_BUILD_OK"

cd {cr} && mkdir -p brata_corpus brata_results
{corpus_gen_cmd.strip() or 'echo brata_corpus_noop'}
if [ ! -s {corpus_file} ]; then
  echo "BRATA_CORPUS_MISSING: corpus.jsonl not found or empty at {corpus_file}" >&2; exit 1
fi
echo "BRATA_CORPUS_OK"

cd {cr} && mkdir -p brata_results
{replay_cmd.strip() or 'echo brata_replay_noop'}
echo "BRATA_REPLAY_OK"
if [ -d {wm} ]; then
  cp {shlex.quote(corpus_file)} {wm}/corpus.jsonl
  cp {shlex.quote(results_abs)} {wm}/golden_case_results.jsonl
fi
"""

    vol_patches = f"{patch_dir.resolve()}:{BRATA_PATCHES_MOUNT}:ro"
    vol_work = f"{work_dir.resolve()}:{BRATA_WORK_MOUNT}:rw"
    cmd = [
        *_docker_run_base(),
        "-v", vol_patches,
        "-v", vol_work,
        image,
        "bash", "-lc", inner,
    ]

    _LOG.info("golden track: docker run --rm image=%s", image)
    exit_code, stdout, stderr = _run_docker(cmd, timeout)

    result = TrackResult(track="golden", exit_code=exit_code, stdout=stdout, stderr=stderr)

    if exit_code != 0:
        combined = stdout + stderr
        if (
            "BRATA_APPLY_FAIL" in combined
            or "BRATA_FIX_RUN_MISSING" in combined
            or (exit_code == 2 and "BRATA_APPLY_OK" not in combined)
        ):
            result.failure_stage = "patch_apply"
        elif "BRATA_BUILD_OK" not in combined:
            result.failure_stage = "harness_build"
        elif "BRATA_CORPUS_OK" not in combined:
            result.failure_stage = "corpus_gen"
        else:
            result.failure_stage = "replay"
        result.failure_reason = (stderr or stdout)[-3000:]
        return result

    corpus_dst = work_dir / "corpus.jsonl"
    results_dst = work_dir / "golden_case_results.jsonl"
    if not corpus_dst.is_file() or corpus_dst.stat().st_size == 0:
        _LOG.warning("golden track: host corpus missing after run")
        result.failure_stage = "docker_cp"
        result.failure_reason = "corpus export to host failed or empty"
        return result
    if not results_dst.is_file() or results_dst.stat().st_size == 0:
        _LOG.warning("golden track: host case_results missing after run")
        result.failure_stage = "docker_cp"
        result.failure_reason = "case_results export to host failed or empty"
        return result
    ok, reason, _n_valid, n_invalid = validate_case_results_file(results_dst)
    if not ok:
        _LOG.warning("golden track: invalid case_results: %s", reason)
        result.failure_stage = "replay"
        result.failure_reason = reason
        return result
    if n_invalid:
        _LOG.warning("golden track: case_results had %d invalid lines ignored", n_invalid)

    result.success = True
    result.corpus_path = corpus_dst
    result.case_results_path = results_dst
    result.case_results = load_case_results(results_dst)
    _LOG.info("golden track: success, n_cases=%d", len(result.case_results))
    return result


# ---------------------------------------------------------------------------
# Candidate track
# ---------------------------------------------------------------------------

def run_candidate_track(
    *,
    image: str,
    container_repo: str,
    candidate_patch: str,
    harness_patch: str,
    build_cmd: str,
    replay_cmd: str,
    corpus_host_path: Path,
    pre_install_cmd: str = "",
    work_dir: Path,
    timeout: int = 600,
) -> TrackResult:
    """
    Run the candidate track in a fresh container:
      apply candidate_patch → build → apply harness_patch → build again → inject corpus → replay

    Corpus is injected via read-only volume mount at BRATA_INPUT_MOUNT.
    Build failure attribution:
      - After candidate_patch only → failure_stage = 'candidate_build'
      - After harness_patch added → failure_stage = 'harness_build'
    """
    patch_dir = work_dir / "patches_candidate"
    _write_patches(patch_dir, **{
        "candidate.patch": candidate_patch,
        "harness.patch": harness_patch,
    })

    cr = shlex.quote(container_repo)
    results_rel = BRATA_RESULTS_REL
    wm = BRATA_WORK_MOUNT

    # Apply both patches together before building.
    # Rationale: harness_patch often modifies CMakeLists.txt to add harness targets,
    # so we cannot build with build_cmd before harness_patch is applied.
    # We still report patch_apply / build / replay failure stages for attribution.
    pre_install_step = f"{pre_install_cmd.strip()}\n" if pre_install_cmd.strip() else ""
    corpus_file = f"{container_repo}/brata_corpus/corpus.jsonl"
    prepare_step = (
        _build_fix_run_inner(fix_patch_name="candidate.patch", test_patch_name="harness.patch")
        if _use_fix_run()
        else _build_apply_inner(container_repo, "candidate.patch", "harness.patch")
    )
    inner = f"""\
set -euo pipefail

{pre_install_step}{prepare_step}
echo "BRATA_APPLY_OK"

cd {cr}
{build_cmd.strip() or 'echo brata_build_noop'}
echo "BRATA_BUILD_OK"

cd {cr} && mkdir -p brata_corpus brata_results
cp {BRATA_INPUT_MOUNT}/corpus.jsonl brata_corpus/corpus.jsonl
if [ ! -s {corpus_file} ]; then
  echo "BRATA_CORPUS_MISSING: injected corpus.jsonl is empty at {corpus_file}" >&2; exit 1
fi
echo "BRATA_CORPUS_INJECTED"

cd {cr} && mkdir -p brata_results
{replay_cmd.strip() or 'echo brata_replay_noop'}
echo "BRATA_REPLAY_OK"
if [ -d {wm} ]; then
  cp {shlex.quote(f"{container_repo}/{results_rel}")} {wm}/candidate_case_results.jsonl
fi
"""

    vol_patches = f"{patch_dir.resolve()}:{BRATA_PATCHES_MOUNT}:ro"
    vol_input = f"{corpus_host_path.parent.resolve()}:{BRATA_INPUT_MOUNT}:ro"
    vol_work = f"{work_dir.resolve()}:{BRATA_WORK_MOUNT}:rw"
    cmd = [
        *_docker_run_base(),
        "-v", vol_patches,
        "-v", vol_input,
        "-v", vol_work,
        image,
        "bash", "-lc", inner,
    ]

    _LOG.info("candidate track: docker run --rm image=%s", image)
    exit_code, stdout, stderr = _run_docker(cmd, timeout)

    result = TrackResult(track="candidate", exit_code=exit_code, stdout=stdout, stderr=stderr)

    if exit_code != 0:
        combined = stdout + stderr
        if "BRATA_APPLY_OK" not in combined:
            result.failure_stage = "patch_apply"
        elif "BRATA_BUILD_OK" not in combined:
            result.failure_stage = "candidate_build"
        elif "BRATA_CORPUS_INJECTED" not in combined:
            result.failure_stage = "corpus_gen"
        else:
            result.failure_stage = "replay"
        result.failure_reason = (stderr or stdout)[-3000:]
        return result

    results_dst = work_dir / "candidate_case_results.jsonl"
    if not results_dst.is_file() or results_dst.stat().st_size == 0:
        _LOG.warning("candidate track: host case_results missing after run")
        result.failure_stage = "docker_cp"
        result.failure_reason = "case_results export to host failed or empty"
        return result
    ok, reason, _n_valid, n_invalid = validate_case_results_file(results_dst)
    if not ok:
        _LOG.warning("candidate track: invalid case_results: %s", reason)
        result.failure_stage = "replay"
        result.failure_reason = reason
        return result
    if n_invalid:
        _LOG.warning("candidate track: case_results had %d invalid lines ignored", n_invalid)

    result.success = True
    result.case_results_path = results_dst
    result.case_results = load_case_results(results_dst)
    _LOG.info("candidate track: success, n_cases=%d", len(result.case_results))
    return result
