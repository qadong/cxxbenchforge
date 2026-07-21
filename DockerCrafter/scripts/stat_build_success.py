#!/usr/bin/env python3
"""Compute dataset statistics from build_success.jsonl."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from urllib.parse import urlparse


CPP_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".c++",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".h++",
    ".ipp",
    ".inl",
}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "build",
    "cmake-build-debug",
    "cmake-build-release",
    "node_modules",
    "__pycache__",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def repo_key(row: dict) -> str:
    return row.get("repo_url") or row.get("repo") or row.get("project_name") or row["instance_id"]


def repo_name_from_url(repo_url: str | None) -> str | None:
    if not repo_url:
        return None
    path = urlparse(repo_url).path.rstrip("/")
    if not path:
        return None
    name = Path(path).name
    if name.endswith(".git"):
        name = name[:-4]
    return name or None


def parse_patch_stats(patch: str | None) -> tuple[int, int, int]:
    if not patch:
        return 0, 0, 0

    files = 0
    hunks = 0
    changed_lines = 0
    in_cpp_file = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            paths = [part[2:] for part in parts[2:4] if part.startswith(("a/", "b/"))]
            in_cpp_file = any(Path(path).suffix.lower() in CPP_SUFFIXES for path in paths)
            if in_cpp_file:
                files += 1
        elif in_cpp_file and line.startswith("@@"):
            hunks += 1
        elif in_cpp_file and line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            changed_lines += 1
    return files, hunks, changed_lines


def verification_details(row: dict) -> dict:
    details = row.get("verify_result")
    if isinstance(details, dict):
        return details
    details = row.get("final_details")
    if isinstance(details, dict):
        return details
    return {}


def numeric_count(details: dict, count_key: str, tests_key: str) -> int | None:
    value = details.get(count_key)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float):
        return int(value)
    tests = details.get(tests_key)
    if isinstance(tests, list):
        return len(tests)
    return None


def source_candidates(row: dict, roots: list[Path]) -> list[Path]:
    instance_id = row.get("instance_id")
    repo_name = repo_name_from_url(row.get("repo_url")) or row.get("project_name")
    candidates = []
    for root in roots:
        if instance_id:
            candidates.append(root / instance_id)
            if repo_name:
                candidates.append(root / instance_id / repo_name)
        if repo_name:
            candidates.append(root / repo_name)
    return candidates


def choose_source_dir(row: dict, roots: list[Path]) -> Path | None:
    for candidate in source_candidates(row, roots):
        if not candidate.is_dir():
            continue
        if (candidate / ".git").is_dir():
            return candidate
        subdirs = [p for p in candidate.iterdir() if p.is_dir() and p.name not in SKIP_DIRS]
        git_subdirs = [p for p in subdirs if (p / ".git").is_dir()]
        if len(git_subdirs) == 1:
            return git_subdirs[0]
        return candidate
    return None


def count_cpp_source(path: Path) -> tuple[int, int]:
    files = 0
    loc = 0
    for source in path.rglob("*"):
        if not source.is_file() or source.suffix.lower() not in CPP_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in source.relative_to(path).parts[:-1]):
            continue
        files += 1
        try:
            with source.open(encoding="utf-8", errors="ignore") as f:
                loc += sum(1 for line in f if line.strip())
        except OSError:
            continue
    return loc, files


def mean(values: list[int]) -> float | None:
    return statistics.mean(values) if values else None


def median(values: list[int]) -> float | None:
    return statistics.median(values) if values else None


def format_number(value: float | None, *, one_decimal: bool = False, k_suffix: bool = False) -> str:
    if value is None:
        return "NA"
    if k_suffix:
        return f"{value / 1000:.1f}k"
    if one_decimal:
        return f"{value:.1f}"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def latex_table(stats: dict[str, str], caption: str) -> str:
    return rf"""\begin{{table}}[h!]
\centering
\caption{{{caption}}}
\label{{tab:data-stats}}
\begin{{threeparttable}}
    \begin{{tabular}}{{llrr}}
        \toprule
        \textbf{{Level}} & \textbf{{\#Item}} & \textbf{{Average}} & \textbf{{Median}} \\
        \midrule
        \multirow{{3}}{{*}}{{Repo}}    & Repositories    & {stats['repositories']}       &                 \\
                                 & LoC\tnote{{*}}      & {stats['loc_avg']}    & {stats['loc_median']}           \\
                                 & Files\tnote{{*}}    & {stats['repo_files_avg']}      & {stats['repo_files_median']}             \\
        \midrule
        \multirow{{6}}{{*}}{{Instance}} & Instances       & {stats['instances']}      &                 \\
                                 & Files\tnote{{\dag}}     & {stats['patch_files_avg']}      & {stats['patch_files_median']}               \\
                                 & Hunks\tnote{{\dag}}     & {stats['patch_hunks_avg']}     & {stats['patch_hunks_median']}               \\
                                 & Lines\tnote{{\dag}}     & {stats['patch_lines_avg']}    & {stats['patch_lines_median']}              \\
                                 & F2P test cases  & {stats['f2p_avg']}      & {stats['f2p_median']}              \\
                                 & P2P test cases  & {stats['p2p_avg']}   & {stats['p2p_median']}             \\
        \bottomrule
    \end{{tabular}}
    \begin{{tablenotes}}
        \item[*] Only count \textit{{CPP}} code. NA means no local source checkout was found.
        \item[\dag] Stats of \textit{{CPP}} changes in gold patch.
    \end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}"""


def build_stats(rows: list[dict], repo_roots: list[Path]) -> tuple[dict[str, str], list[str]]:
    unique_repos: dict[str, dict] = {}
    for row in rows:
        unique_repos.setdefault(repo_key(row), row)

    repo_locs = []
    repo_files = []
    missing_sources = []
    for key, row in unique_repos.items():
        source_dir = choose_source_dir(row, repo_roots)
        if source_dir is None:
            missing_sources.append(key)
            continue
        loc, files = count_cpp_source(source_dir)
        repo_locs.append(loc)
        repo_files.append(files)

    patch_files = []
    patch_hunks = []
    patch_lines = []
    f2p_counts = []
    p2p_counts = []
    for row in rows:
        files, hunks, lines = parse_patch_stats(row.get("golden_patch") or row.get("patch"))
        patch_files.append(files)
        patch_hunks.append(hunks)
        patch_lines.append(lines)

        details = verification_details(row)
        f2p = numeric_count(details, "f2p_count", "f2p_tests")
        if f2p is not None:
            f2p_counts.append(f2p)
        p2p = numeric_count(details, "p2p_count", "p2p_tests")
        if p2p is not None:
            p2p_counts.append(p2p)

    stats = {
        "repositories": format_number(len(unique_repos)),
        "instances": format_number(len(rows)),
        "loc_avg": format_number(mean(repo_locs), one_decimal=True, k_suffix=True),
        "loc_median": format_number(median(repo_locs), one_decimal=True, k_suffix=True),
        "repo_files_avg": format_number(mean(repo_files), one_decimal=True),
        "repo_files_median": format_number(median(repo_files)),
        "patch_files_avg": format_number(mean(patch_files), one_decimal=True),
        "patch_files_median": format_number(median(patch_files)),
        "patch_hunks_avg": format_number(mean(patch_hunks), one_decimal=True),
        "patch_hunks_median": format_number(median(patch_hunks)),
        "patch_lines_avg": format_number(mean(patch_lines), one_decimal=True),
        "patch_lines_median": format_number(median(patch_lines)),
        "f2p_avg": format_number(mean(f2p_counts), one_decimal=True),
        "f2p_median": format_number(median(f2p_counts)),
        "p2p_avg": format_number(mean(p2p_counts), one_decimal=True),
        "p2p_median": format_number(median(p2p_counts)),
    }
    return stats, missing_sources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print LaTeX dataset statistics for build_success.jsonl."
    )
    parser.add_argument(
        "jsonl",
        nargs="?",
        default="build_success.jsonl",
        type=Path,
        help="Path to build_success.jsonl.",
    )
    parser.add_argument(
        "--repo-root",
        action="append",
        type=Path,
        default=[],
        help="Root containing local source checkouts. May be passed more than once.",
    )
    parser.add_argument(
        "--caption",
        default=r"Statistics of \dataset{}",
        help="LaTeX caption text.",
    )
    parser.add_argument(
        "--show-missing-sources",
        action="store_true",
        help="Print repo keys whose local source checkout was not found.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_roots = [Path("dockerfile_playground")]
    repo_roots = args.repo_root or default_roots
    rows = read_jsonl(args.jsonl)
    stats, missing_sources = build_stats(rows, repo_roots)
    print(latex_table(stats, args.caption))
    if args.show_missing_sources and missing_sources:
        print("\nMissing local source checkouts:")
        for repo in missing_sources:
            print(f"- {repo}")


if __name__ == "__main__":
    main()
