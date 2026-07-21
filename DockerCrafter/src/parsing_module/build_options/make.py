from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path, parse_help_to_graph
from .schema import BuildOption, BuildOptionGraph


class MakeAdapter(SimpleFileAdapter):
    build_system_name = "Make"
    help_command = ["make", "help"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path() or self.project_dir / "Makefile"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry.exists() else self.entry_file,
        )
        if entry.exists():
            content = entry.read_text(encoding="utf-8", errors="ignore")
            self._parse_make_content(content, graph, graph.entry_file or "Makefile")
        else:
            graph.warnings.append("Makefile not found")
        runtime_graph = parse_help_to_graph(self.get_options_as_str(), self.build_system_name, graph.entry_file)
        graph.warnings.extend(runtime_graph.warnings)
        for option in runtime_graph.options.values():
            add_option(graph, option)
        return graph

    def _parse_make_content(self, content: str, graph: BuildOptionGraph, defined_in: str) -> None:
        assign_pattern = re.compile(r"^(?P<name>[A-Z][A-Z0-9_]+)\s*(?:\?=|:=|=)\s*(?P<default>.+)$", re.MULTILINE)
        for match in assign_pattern.finditer(content):
            add_option(
                graph,
                BuildOption(
                    name=match.group("name"),
                    kind="string",
                    default=match.group("default").strip(),
                    description="Variable defined in Makefile",
                    defined_in=defined_in,
                    source="static",
                    confidence=0.6,
                    metadata={"evidence": [match.group(0).strip()]},
                ),
            )
        for ifdef_match in re.finditer(r"^\s*ifn?def\s+([A-Z][A-Z0-9_]+)", content, re.MULTILINE):
            ref = ifdef_match.group(1)
            for option in graph.options.values():
                if option.name == ref:
                    continue
                option.metadata.setdefault("guards", []).append(ref)
