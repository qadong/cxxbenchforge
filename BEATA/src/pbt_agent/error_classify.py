"""
Classify compiler/linker stderr into routing kinds for the LangGraph router (plan §1c).
Uses rules first; optional LLM hook can override.
"""
from __future__ import annotations

import re
from typing import Literal

ErrorKind = Literal["missing_dependency", "codegen", "property", "unknown"]


_MISSING_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"fatal error:\s+'[^']+'\s+file not found", re.I), "header"),
    (re.compile(r"cannot find\s+['\"]?[^\s'\"]+['\"]?", re.I), "include"),
    (re.compile(r"No package\s+['\"]", re.I), "pkg_config"),
    (re.compile(r"Package\s+['\"][^'\"]+['\"]\s+not found", re.I), "cmake_pkg"),
    (re.compile(r"Unable to find package", re.I), "cmake_pkg"),
    (re.compile(r"undefined reference to", re.I), "link"),
    (re.compile(r"cannot find -l", re.I), "link"),
    (re.compile(r"ld:.*not found", re.I), "link"),
    (re.compile(r"Could NOT find \w+", re.I), "cmake_find"),
    (re.compile(r"ImportError:|ModuleNotFoundError:", re.I), "python_dep"),
)


def classify_build_error(stderr: str, stdout: str = "") -> ErrorKind:
    """
    Return routing kind. Heuristic: dependency-related toolchain messages -> missing_dependency.
    """
    blob = f"{stderr}\n{stdout}"
    if not blob.strip():
        return "unknown"

    for pat, _ in _MISSING_PATTERNS:
        if pat.search(blob):
            return "missing_dependency"

    # Syntax / type errors in user test code -> codegen
    if re.search(r"error:\s+expected|error:\s+no matching|error:\s+invalid", blob, re.I):
        return "codegen"
    if re.search(r"syntax error|parse error", blob, re.I):
        return "codegen"

    # Assertions / test failures after link
    if re.search(r"Assertion|EXPECT_|FAILED\s+\[", blob):
        return "property"

    return "unknown"
