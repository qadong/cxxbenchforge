from __future__ import annotations

import re
from pathlib import Path

from .schema import BuildOption, BuildOptionGraph


CLI_OPTION_RE = re.compile(r"(?P<flag>--[A-Za-z0-9][A-Za-z0-9_\-\.]*)(?:[=\s](?P<value>[A-Z0-9_<>\|\[\]\-:,/]+))?")


def merge_metadata(*metadata_items: dict) -> dict:
    merged: dict = {}
    evidence: list[str] = []
    for item in metadata_items:
        for key, value in item.items():
            if key == "evidence":
                evidence.extend(value)
            elif key not in merged:
                merged[key] = value
    if evidence:
        merged["evidence"] = list(dict.fromkeys(evidence))
    return merged


def merge_option(existing: BuildOption | None, candidate: BuildOption, source: str | None = None) -> BuildOption:
    if existing is None:
        return candidate
    return BuildOption(
        name=candidate.name,
        kind=existing.kind or candidate.kind,
        default=existing.default or candidate.default,
        description=existing.description or candidate.description,
        choices=existing.choices or candidate.choices,
        depends_on=sorted(set(existing.depends_on) | set(candidate.depends_on)),
        negative_depends_on=sorted(set(existing.negative_depends_on) | set(candidate.negative_depends_on)),
        conflicts_with=sorted(set(existing.conflicts_with) | set(candidate.conflicts_with)),
        defined_in=existing.defined_in or candidate.defined_in,
        source=source or existing.source or candidate.source,
        confidence=max(existing.confidence, candidate.confidence),
        metadata=merge_metadata(existing.metadata, candidate.metadata),
    )


def merge_graphs(base_graph: BuildOptionGraph, *graphs: BuildOptionGraph) -> BuildOptionGraph:
    merged = BuildOptionGraph(
        build_system=base_graph.build_system,
        entry_file=base_graph.entry_file,
        warnings=[],
    )
    merged.warnings.extend(base_graph.warnings)
    for graph in graphs:
        merged.warnings.extend(graph.warnings)
        for node_id, node in graph.nodes.items():
            merged.nodes.setdefault(node_id, node)
        for edge in graph.edges:
            merged.add_edge(
                edge.source,
                edge.target,
                edge.type,
                condition=edge.condition,
                defined_in=edge.defined_in,
                confidence=edge.confidence,
                metadata=edge.metadata,
            )
        for name, option in graph.options.items():
            existing = merged.options.get(name)
            merged.options[name] = merge_option(existing, option, source="merged" if existing else option.source)
    return merged


def add_option(graph: BuildOptionGraph, option: BuildOption) -> None:
    graph.options[option.name] = merge_option(graph.options.get(option.name), option, source=option.source)


def normalize_rel_path(project_dir: Path, path: Path) -> str:
    return str(path.relative_to(project_dir))


def parse_help_to_graph(output: str, build_system: str, entry_file: str | None, default_kind: str = "string") -> BuildOptionGraph:
    graph = BuildOptionGraph(build_system=build_system, entry_file=entry_file)
    if output.lower().startswith("error:"):
        graph.warnings.append(output)
        return graph

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("--"):
            continue
        match = CLI_OPTION_RE.search(line)
        if not match:
            continue
        flag = match.group("flag")
        name = normalize_option_name(flag)
        value = (match.group("value") or "").strip()
        kind, choices = infer_kind_and_choices(value, default_kind=default_kind)
        description = line.split(flag, 1)[1].strip(" =:\t")
        option = BuildOption(
            name=name,
            kind=kind,
            default="",
            description=description,
            choices=choices,
            defined_in=entry_file or "runtime",
            source="runtime",
            confidence=0.65,
            metadata={"flag": flag, "evidence": [line]},
        )
        add_option(graph, option)
    return graph


def normalize_option_name(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_").replace(".", "_").upper()


def infer_kind_and_choices(value: str, default_kind: str = "string") -> tuple[str, list[str]]:
    cleaned = value.strip()
    if not cleaned:
        return default_kind, []
    upper = cleaned.upper()
    if upper in {"ON", "OFF", "YES", "NO", "TRUE", "FALSE"}:
        return "bool", []
    if "|" in cleaned:
        choices = [item.strip() for item in cleaned.split("|") if item.strip()]
        return "enum", choices
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return default_kind, []
    if "," in cleaned and all(token.strip() for token in cleaned.split(",")):
        choices = [item.strip() for item in cleaned.split(",") if item.strip()]
        if 1 < len(choices) <= 8:
            return "enum", choices
    return default_kind, []


def find_option_refs(expression: str, ignore_prefixes: tuple[str, ...] = ("CMAKE_",)) -> set[str]:
    keywords = {
        "AND", "OR", "NOT", "ON", "OFF", "TRUE", "FALSE", "BOOL", "IF", "ELSE",
        "EQUAL", "EXISTS", "DEFINED", "STREQUAL", "VERSION_LESS", "VERSION_GREATER",
        "LESS", "GREATER", "MATCHES", "IN", "ENABLE", "DISABLE",
    }
    refs = set()
    for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expression):
        if token.upper() in keywords:
            continue
        if any(token.startswith(prefix) for prefix in ignore_prefixes):
            continue
        refs.add(token)
    return refs
