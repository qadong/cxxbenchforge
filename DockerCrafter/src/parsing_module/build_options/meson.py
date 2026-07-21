from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path, parse_help_to_graph
from .schema import BuildOption, BuildOptionGraph


class MesonAdapter(SimpleFileAdapter):
    build_system_name = "Meson"
    help_command = ["meson", "setup", "--help"]

    def build_option_graph(self) -> BuildOptionGraph:
        graph = BuildOptionGraph(build_system=self.build_system_name, entry_file=self.entry_file)
        options_file = self.project_dir / "meson_options.txt"
        if options_file.exists():
            graph.entry_file = normalize_rel_path(self.project_dir, options_file)
            content = options_file.read_text(encoding="utf-8", errors="ignore")
            self._parse_options_file(content, graph, graph.entry_file)
        else:
            entry = self.get_entry_path()
            if entry and entry.exists():
                graph.entry_file = normalize_rel_path(self.project_dir, entry)
                content = entry.read_text(encoding="utf-8", errors="ignore")
                self._parse_meson_file(content, graph, graph.entry_file)
            else:
                graph.warnings.append("meson.build/meson_options.txt not found")

        runtime_graph = parse_help_to_graph(self.get_options_as_str(), self.build_system_name, graph.entry_file)
        graph.warnings.extend(runtime_graph.warnings)
        for option in runtime_graph.options.values():
            add_option(graph, option)
        return graph

    def _parse_options_file(self, content: str, graph: BuildOptionGraph, defined_in: str) -> None:
        pattern = re.compile(
            r"option\s*\(\s*'(?P<name>[^']+)'\s*,\s*type\s*:\s*'(?P<kind>[^']+)'.*?(?:value\s*:\s*(?P<default>[^,\n\)]+))?.*?(?:description\s*:\s*'(?P<description>[^']*)')?.*?\)",
            re.DOTALL,
        )
        for match in pattern.finditer(content):
            kind = match.group("kind").strip().lower()
            default = (match.group("default") or "").strip().strip("[]'")
            desc = (match.group("description") or "").strip()
            block = match.group(0)
            choices = []
            choices_match = re.search(r"choices\s*:\s*\[([^\]]+)\]", block, re.DOTALL)
            if choices_match:
                choices = [item.strip().strip("'\"") for item in choices_match.group(1).split(",") if item.strip()]
                kind = "enum"
            option = BuildOption(
                name=match.group("name").replace("-", "_").upper(),
                kind="bool" if kind == "boolean" else kind,
                default=default,
                description=desc,
                choices=choices,
                defined_in=defined_in,
                source="static",
                confidence=0.85,
                metadata={"evidence": [block.strip()]},
            )
            add_option(graph, option)

    def _parse_meson_file(self, content: str, graph: BuildOptionGraph, defined_in: str) -> None:
        for match in re.finditer(r"get_option\s*\(\s*'([^']+)'\s*\)", content):
            name = match.group(1).replace("-", "_").upper()
            if name not in graph.options:
                add_option(
                    graph,
                    BuildOption(
                        name=name,
                        kind="string",
                        description="Referenced in meson.build",
                        defined_in=defined_in,
                        source="static",
                        confidence=0.45,
                        metadata={"evidence": [match.group(0)]},
                    ),
                )
