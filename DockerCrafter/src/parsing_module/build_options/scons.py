from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path, parse_help_to_graph
from .schema import BuildOption, BuildOptionGraph


class SConsAdapter(SimpleFileAdapter):
    build_system_name = "Scons"
    help_command = ["scons", "-h"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path() or self.project_dir / "SConstruct"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry.exists() else self.entry_file,
        )
        if entry.exists():
            content = entry.read_text(encoding="utf-8", errors="ignore")
            self._parse_scons_content(content, graph, graph.entry_file or "SConstruct")
        else:
            graph.warnings.append("SConstruct/SConscript not found")
        runtime_graph = parse_help_to_graph(self.get_options_as_str(), self.build_system_name, graph.entry_file)
        graph.warnings.extend(runtime_graph.warnings)
        for option in runtime_graph.options.values():
            add_option(graph, option)
        return graph

    def _parse_scons_content(self, content: str, graph: BuildOptionGraph, defined_in: str) -> None:
        pattern = re.compile(
            r"(BoolVariable|EnumVariable|PathVariable|ListVariable)\s*\(\s*['\"](?P<name>[^'\"]+)['\"]\s*,\s*['\"](?P<description>[^'\"]*)['\"](?:\s*,\s*(?P<default>[^,\)]+))?",
            re.MULTILINE,
        )
        for match in pattern.finditer(content):
            constructor = match.group(1)
            kind = {
                "BoolVariable": "bool",
                "EnumVariable": "enum",
                "PathVariable": "path",
                "ListVariable": "list",
            }.get(constructor, "string")
            add_option(
                graph,
                BuildOption(
                    name=match.group("name").replace("-", "_").upper(),
                    kind=kind,
                    default=(match.group("default") or "").strip(),
                    description=match.group("description"),
                    defined_in=defined_in,
                    source="static",
                    confidence=0.8,
                    metadata={"evidence": [match.group(0).strip()]},
                ),
            )
