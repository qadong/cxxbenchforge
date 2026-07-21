"""
Normalized observations for differential evaluation (weak oracle).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Tuple


def _strip_paths_and_timestamps(text: str) -> str:
    if not text:
        return ""
    # Collapse Windows paths and common temp prefixes (best-effort)
    s = text.replace("\r\n", "\n")
    s = re.sub(r"/tmp/[^\s]+", "<TMP>", s)
    s = re.sub(r"([A-Za-z]:)?/[^\s:]+/[^\s:]+", "<PATH>", s)
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\S*", "<TIME>", s)
    return s.strip()


def normalize_observation(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    max_chars: int = 32_000,
) -> dict[str, Any]:
    """
    Produce a deterministic, comparable summary of process output.
    """
    out = _strip_paths_and_timestamps(stdout)[-max_chars:]
    err = _strip_paths_and_timestamps(stderr)[-max_chars:]
    payload = f"{exit_code}\n---OUT---\n{out}\n---ERR---\n{err}"
    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:16]
    return {
        "exit_code": exit_code,
        "stdout_norm": out,
        "stderr_norm": err,
        "sha256_prefix": digest,
    }


_GIT_APPLY_FAILURE = re.compile(
    r"(corrupt patch|patch does not apply|does not match index|unrecognized input|bad signature|"
    r"patch fragment without header|error:\s+bad config)",
    re.I,
)


def observation_indicates_patch_apply_failure(obs: dict[str, Any]) -> bool:
    """
    True when stderr/stdout looks like ``git apply`` / patch plumbing failed, not the project test harness.

    If both G and P tracks hit this *and* NormObs matches, the run never reached a meaningful test oracle —
    ``observations_match`` must not be treated as a successful differential verdict.
    """
    if obs.get("status") == "error":
        return True
    text = f"{obs.get('stderr_norm', '')}\n{obs.get('stdout_norm', '')}"
    return bool(_GIT_APPLY_FAILURE.search(text))


def observations_match(obs_a: dict[str, Any], obs_b: dict[str, Any]) -> bool:
    """True if normalized observations are considered equal."""
    return (
        obs_a.get("exit_code") == obs_b.get("exit_code")
        and obs_a.get("sha256_prefix") == obs_b.get("sha256_prefix")
    )


def repeat_runs_stable(
    run_fn,
    *,
    repeats: int = 3,
) -> Tuple[bool, list[dict[str, Any]]]:
    """
    run_fn: callable returning dict from normalize_observation after one run.
    Returns (stable, list of obs).
    """
    results: list[dict[str, Any]] = []
    for _ in range(repeats):
        results.append(run_fn())
    if len(results) < 2:
        return True, results
    first = results[0]["sha256_prefix"]
    stable = all(r.get("sha256_prefix") == first for r in results)
    return stable, results


@dataclass
class RunCapture:
    exit_code: int
    stdout: str
    stderr: str

    def to_norm(self) -> dict[str, Any]:
        return normalize_observation(self.stdout, self.stderr, self.exit_code)
