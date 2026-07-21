#!/usr/bin/env python3
"""Generate the per-repository LaTeX table."""

from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from stat_build_success import choose_source_dir, count_cpp_source, read_jsonl


CATEGORY_ORDER = [
    "Core/System/Data Infrastructure",
    "Developer Tooling & Programming Languages",
    "Scientific, AI & Robotics",
    "Web, Cloud & Networking",
    "User-facing Applications & Media",
]

CATEGORY_MERGE = {
    "Core C++ Libraries": "Core/System/Data Infrastructure",
    "Systems/Embedded/IPC": "Core/System/Data Infrastructure",
    "Database/Blockchain": "Core/System/Data Infrastructure",
    "Data/Serialization": "Core/System/Data Infrastructure",
    "Dev Tools & Testing": "Developer Tooling & Programming Languages",
    "Languages/Compilers/Parsing": "Developer Tooling & Programming Languages",
    "Scientific/AI/Robotics": "Scientific, AI & Robotics",
    "Web/Cloud/Networking": "Web, Cloud & Networking",
    "Graphics/Media/Games": "User-facing Applications & Media",
    "UI/Desktop": "User-facing Applications & Media",
}

LICENSE_OVERRIDES = {
    "CLIUtils/CLI11": "BSD-3-Clause",
    "ChaiScript/ChaiScript": "BSD-3-Clause",
    "CrowCpp/Crow": "BSD-3-Clause",
    "IJHack/QtPass": "GPL-3.0",
    "MikePopoloski/slang": "MIT",
    "OctoMap/octomap": "BSD-3-Clause",
    "PDAL/PDAL": "BSD-3-Clause",
    "PrismLauncher/PrismLauncher": "GPL-3.0",
    "Tencent/rapidjson": "MIT",
    "Viatorus/emio": "MIT",
    "ericniebler/range-v3": "BSL-1.0",
    "ethereum/evmone": "Apache-2.0",
    "flexible-collision-library/fcl": "BSD-3-Clause",
    "foonathan/memory": "Zlib",
    "foonathan/type_safe": "MIT",
    "gabime/spdlog": "MIT",
    "google/highway": "Apache-2.0",
    "nfrechette/rtm": "MIT",
    "ompl/ompl": "BSD-3-Clause",
    "qicosmos/cinatra": "MIT",
    "shaka-project/shaka-packager": "BSD-3-Clause",
    "symengine/symengine": "MIT",
}


def repo_slug(repo_url: str) -> str:
    return repo_url.split("github.com/", 1)[1].removesuffix(".git")


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def format_loc(loc: int | None) -> str:
    if loc is None:
        return "NA"
    return f"{loc / 1000:.1f}k"


def github_license(repo_url: str) -> str:
    slug = repo_slug(repo_url)
    if slug in LICENSE_OVERRIDES:
        return LICENSE_OVERRIDES[slug]
    request = urllib.request.Request(
        f"https://api.github.com/repos/{slug}",
        headers={"Accept": "application/vnd.github+json"},
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.load(response)
    except (OSError, urllib.error.HTTPError, urllib.error.URLError):
        return "N/A"
    license_info = data.get("license") or {}
    spdx_id = license_info.get("spdx_id")
    if not spdx_id or spdx_id == "NOASSERTION":
        return "N/A"
    return spdx_id


def load_classifications(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["repo_url"]: row for row in csv.DictReader(f)}


def build_repo_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    rows = read_jsonl(args.jsonl)
    classifications = load_classifications(args.classifications)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    instance_counts: Counter[str] = Counter()
    for row in rows:
        repo_url = row.get("repo_url")
        if not repo_url:
            continue
        by_repo[repo_url].append(row)
        instance_counts[repo_url] += 1

    output = []
    for repo_url, repo_rows in by_repo.items():
        classification = classifications[repo_url]
        source_dir = next(
            (path for row in repo_rows if (path := choose_source_dir(row, args.repo_root)) is not None),
            None,
        )
        loc = None
        files = None
        if source_dir is not None:
            loc, files = count_cpp_source(source_dir)
        output.append(
            {
                "type": CATEGORY_MERGE[classification["category"]],
                "repo": repo_slug(repo_url),
                "license": github_license(repo_url) if args.fetch_licenses else "N/A",
                "instances": instance_counts[repo_url],
                "files": files,
                "loc": loc,
            }
        )
    return output


def latex_table(rows: list[dict[str, object]]) -> str:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["type"])].append(row)

    lines = [
        r"\begin{table}[h!]",
        r"    \centering",
        r"    \caption{A detailed list of repositories included in the initial release of \toolname{}.}",
        r"    \label{tab:repo-list}",
        r"    \begin{tabular}{l l l r r r}",
        r"        \toprule",
        r"        \textbf{Type} & \textbf{Repository} & \textbf{License} & \textbf{\#Instances} & \textbf{\#Files} & \textbf{LoC} \\",
        r"        \midrule",
    ]

    first_group = True
    for category in CATEGORY_ORDER:
        group = sorted(grouped.get(category, []), key=lambda row: (-int(row["instances"]), str(row["repo"]).lower()))
        if not group:
            continue
        if not first_group:
            lines.append(r"        \midrule")
        first_group = False
        for index, row in enumerate(group):
            type_cell = rf"\multirow{{{len(group)}}}{{*}}{{{latex_escape(category)}}}" if index == 0 else ""
            files = "NA" if row["files"] is None else str(row["files"])
            line = (
                f"        {type_cell} & {latex_escape(str(row['repo']))} & "
                f"{latex_escape(str(row['license']))} & {row['instances']} & "
                f"{files} & {format_loc(row['loc'])} \\\\"
            )
            lines.append(line)

    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a LaTeX repo list table.")
    parser.add_argument("--jsonl", type=Path, default=Path("build_success.jsonl"))
    parser.add_argument(
        "--classifications",
        type=Path,
        default=Path("scripts/repo_classifications.csv"),
    )
    parser.add_argument(
        "--repo-root",
        action="append",
        type=Path,
        default=[
            Path("dockerfile_playground"),
            Path("dockerfile_playground/ablation/no_cog"),
            Path("dockerfile_playground/ablation/no_debug"),
        ],
    )
    parser.add_argument(
        "--no-fetch-licenses",
        action="store_false",
        dest="fetch_licenses",
        help="Do not fetch GitHub license metadata; print N/A licenses.",
    )
    parser.set_defaults(fetch_licenses=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_repo_rows(args)
    print(latex_table(rows))


if __name__ == "__main__":
    main()
