"""Line-based replace / insert for repo-relative files (working copy)."""
from __future__ import annotations

from typing import Literal


def normalize_repo_rel_path(file: str) -> str:
    p = (file or "").replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def split_lines(text: str) -> list[str]:
    if not text:
        return []
    return text.split("\n")


def join_lines(lines: list[str]) -> str:
    return "\n".join(lines)


def apply_replace(
    lines: list[str],
    start_line: int,
    end_line: int,
    new_text: str,
) -> tuple[list[str] | None, str]:
    """
    Replace inclusive 1-based [start_line, end_line] with new_text lines (split on ``\\n``).
    Empty file: only (1, 1) allowed — writes ``new_text`` as the whole file.
    """
    new_lines = new_text.split("\n")
    n = len(lines)
    if start_line > end_line or start_line < 1:
        return None, "invalid line_region: require start_line <= end_line and start_line >= 1"
    if n == 0:
        if start_line == 1 and end_line == 1:
            return new_lines, ""
        return None, "empty file: use replace with line_region 1-1 to set full file, or insert"

    if end_line > n or start_line > n:
        return None, f"invalid line_region: file has {n} lines"

    lo, hi = start_line - 1, end_line - 1
    return lines[:lo] + new_lines + lines[hi + 1 :], ""


def apply_insert(
    lines: list[str],
    start_line: int,
    end_line: int,
    position: Literal["before_region", "after_region"],
    text: str,
) -> tuple[list[str] | None, str]:
    """
    Insert ``text`` (split on ``\\n``) before the first line of the region or after the last line.
    before_region: insert before line ``start_line`` (valid start_line: 1 .. n+1).
    after_region: insert after line ``end_line`` (valid end_line: 1 .. n).
    """
    if start_line > end_line or start_line < 1:
        return None, "invalid line_region: require start_line <= end_line and start_line >= 1"

    chunk = text.split("\n")
    n = len(lines)

    if position == "before_region":
        if start_line > n + 1:
            return None, f"before_region: start_line must be <= {n + 1} for a file with {n} lines"
        idx = start_line - 1
        return lines[:idx] + chunk + lines[idx:], ""

    # after_region
    if end_line > n:
        return None, f"after_region: end_line must be <= {n} for a file with {n} lines"
    idx = end_line
    return lines[:idx] + chunk + lines[idx:], ""
