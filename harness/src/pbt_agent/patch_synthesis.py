"""Build extra_test.patch from baseline vs working snapshots (git-compatible).

Baseline is the post-``golden_patch`` tree when files are loaded from Docker (see ``docker_cat_repo_file``).
"""
from __future__ import annotations

import difflib
import subprocess
import tempfile
from pathlib import Path


def _difflib_unified(path: str, old: str, new: str) -> str:
    a = old.splitlines(True)
    b = new.splitlines(True)
    lines = list(
        difflib.unified_diff(
            a,
            b,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="\n",
        )
    )
    if not lines:
        return ""
    return "".join(lines).strip()


def git_unified_diff(path: str, old: str, new: str, *, timeout: int = 120) -> str:
    """
    One file: prefer ``git diff --no-index`` with labels ``a/{path}`` / ``b/{path}``;
    falls back to :mod:`difflib` if ``git`` is unavailable or fails.
    """
    if old == new:
        return ""
    with tempfile.TemporaryDirectory(prefix="brata_patch_") as d:
        base = Path(d)
        p_old = base / "old"
        p_new = base / "new"
        p_old.write_text(old, encoding="utf-8", newline="\n")
        p_new.write_text(new, encoding="utf-8", newline="\n")
        try:
            r = subprocess.run(
                [
                    "git",
                    "diff",
                    "--no-index",
                    "--label",
                    f"a/{path}",
                    "--label",
                    f"b/{path}",
                    str(p_old),
                    str(p_new),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return _difflib_unified(path, old, new)
        if r.returncode not in (0, 1):
            return _difflib_unified(path, old, new)
        out = (r.stdout or "").strip()
        return out if out else _difflib_unified(path, old, new)


def rebuild_extra_test_patch(baseline: dict[str, str], working: dict[str, str]) -> str:
    """Concatenate per-file diffs for paths present in ``working``, sorted by path."""
    parts: list[str] = []
    for path in sorted(working.keys()):
        old = baseline.get(path, "")
        new = working[path]
        chunk = git_unified_diff(path, old, new)
        if chunk:
            parts.append(chunk)
    return "\n".join(parts).rstrip() + ("\n" if parts else "")
