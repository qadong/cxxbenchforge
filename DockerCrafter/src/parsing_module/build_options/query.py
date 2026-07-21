from __future__ import annotations

from collections import deque

from .schema import BuildOptionGraph


def find_by_keyword(graph: BuildOptionGraph, keyword: str) -> dict:
    needle = keyword.lower()
    return {
        name: option.to_dict()
        for name, option in graph.options.items()
        if needle in name.lower()
        or needle in option.description.lower()
        or any(needle in evidence.lower() for evidence in option.metadata.get("evidence", []))
    }


def get_related_subgraph(graph: BuildOptionGraph, seeds: list[str], max_depth: int = 1) -> dict:
    queue = deque((seed, 0) for seed in seeds if seed in graph.options)
    visited: set[str] = set()
    result: dict[str, dict] = {}
    reverse_edges = _build_reverse_edges(graph)

    while queue:
        name, depth = queue.popleft()
        if name in visited or name not in graph.options:
            continue
        visited.add(name)
        option = graph.options[name]
        result[name] = option.to_dict()
        if depth >= max_depth:
            continue
        neighbors = set(option.depends_on) | set(option.negative_depends_on) | set(option.conflicts_with) | reverse_edges.get(name, set())
        for neighbor in neighbors:
            if neighbor not in visited:
                queue.append((neighbor, depth + 1))
    return result


def summarize_for_llm(graph: BuildOptionGraph, option_names: list[str]) -> list[dict]:
    summary: list[dict] = []
    for name in option_names:
        option = graph.options.get(name)
        if option is None:
            continue
        summary.append(
            {
                "name": option.name,
                "kind": option.kind,
                "default": option.default,
                "description": option.description,
                "depends_on": option.depends_on,
                "negative_depends_on": option.negative_depends_on,
                "conflicts_with": option.conflicts_with,
                "defined_in": option.defined_in,
                "confidence": option.confidence,
            }
        )
    return summary


def _build_reverse_edges(graph: BuildOptionGraph) -> dict[str, set[str]]:
    reverse: dict[str, set[str]] = {}
    for option in graph.options.values():
        for dependency in option.depends_on + option.negative_depends_on + option.conflicts_with:
            reverse.setdefault(dependency, set()).add(option.name)
    return reverse
