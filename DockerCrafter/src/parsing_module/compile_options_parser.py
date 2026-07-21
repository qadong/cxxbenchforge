from __future__ import annotations

import json
from typing import Any

from .build_options import (
    BuildOptionGraph,
    find_by_keyword,
    get_build_system_adapter,
    get_related_subgraph,
    summarize_for_llm,
)
from .utils.build_system_parser import order_build_system


def get_build_options(
    project_dir: str,
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> BuildOptionGraph:
    build_system_name, entry_file = _resolve_build_system(project_dir, build_system_name, entry_file)
    adapter = get_build_system_adapter(project_dir, build_system_name, entry_file)
    if adapter is None:
        return BuildOptionGraph(
            build_system=build_system_name or "Unknown",
            entry_file=entry_file,
            warnings=[f"Build system '{build_system_name}' is not supported for option graph extraction"],
        )
    return adapter.build_option_graph()


def get_build_options_as_str(
    project_dir: str,
    build_system_name: str | None = None,
    entry_file: str | None = None,
    clean_build: bool = True,
    verbose: bool = False,
) -> str:
    build_system_name, entry_file = _resolve_build_system(project_dir, build_system_name, entry_file)
    adapter = get_build_system_adapter(project_dir, build_system_name, entry_file)
    if adapter is None:
        return f"error: build system '{build_system_name}' is not supported for option extraction"
    return adapter.get_options_as_str(clean_build=clean_build, verbose=verbose)


def get_cmake_options_as_str(project_dir: str, clean_build: bool = True, verbose: bool = False) -> str:
    return get_build_options_as_str(
        project_dir=project_dir,
        build_system_name="CMake",
        entry_file="CMakeLists.txt",
        clean_build=clean_build,
        verbose=verbose,
    )


def get_build_options_graph_as_dict(
    project_dir: str,
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> dict[str, Any]:
    return get_build_options(project_dir, build_system_name, entry_file).to_dict()


def get_build_options_graph_as_json(
    project_dir: str,
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> str:
    graph = get_build_options_graph_as_dict(project_dir, build_system_name, entry_file)
    return json.dumps(graph, indent=2, ensure_ascii=False)


def query_build_options_by_keyword(
    project_dir: str,
    keyword: str,
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> dict[str, Any]:
    graph = get_build_options(project_dir, build_system_name, entry_file)
    return find_by_keyword(graph, keyword)


def get_related_build_options(
    project_dir: str,
    seeds: list[str],
    max_depth: int = 1,
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> dict[str, Any]:
    graph = get_build_options(project_dir, build_system_name, entry_file)
    return get_related_subgraph(graph, seeds, max_depth=max_depth)


def summarize_build_options_for_llm(
    project_dir: str,
    option_names: list[str],
    build_system_name: str | None = None,
    entry_file: str | None = None,
) -> list[dict[str, Any]]:
    graph = get_build_options(project_dir, build_system_name, entry_file)
    return summarize_for_llm(graph, option_names)


def _resolve_build_system(
    project_dir: str,
    build_system_name: str | None,
    entry_file: str | None,
) -> tuple[str | None, str | None]:
    if build_system_name and entry_file:
        return build_system_name, entry_file
    detected_build_system_name, detected_entry_file = order_build_system(project_dir)
    return build_system_name or detected_build_system_name, entry_file or detected_entry_file
