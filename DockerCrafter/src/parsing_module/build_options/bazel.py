from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path
from .schema import BuildOption, BuildOptionGraph


class BazelAdapter(SimpleFileAdapter):
    build_system_name = "Bazel"
    help_command = ["bazel", "help", "build"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path()
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry and entry.exists() else self.entry_file,
        )
        self._parse_bazel_files(graph)
        runtime_output = self.get_options_as_str()
        if runtime_output.lower().startswith("error:"):
            graph.warnings.append(runtime_output)
        else:
            for match in re.finditer(r"(?m)^\s*--([a-z0-9_\-]+)\b", runtime_output):
                name = match.group(1).replace("-", "_").upper()
                add_option(
                    graph,
                    BuildOption(
                        name=name,
                        kind="string",
                        description="Bazel build flag",
                        defined_in=graph.entry_file or "runtime",
                        source="runtime",
                        confidence=0.5,
                        metadata={"evidence": [match.group(0).strip()]},
                    ),
                )
        return graph

    def _parse_bazel_files(self, graph: BuildOptionGraph) -> None:
        config_names: set[str] = set()
        for path in self.project_dir.rglob("*"):
            if path.name not in {"BUILD", "BUILD.bazel", ".bazelrc", "MODULE.bazel", "WORKSPACE", "WORKSPACE.bazel"}:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            defined_in = normalize_rel_path(self.project_dir, path)
            for match in re.finditer(r"--config=([A-Za-z0-9_\-]+)", content):
                config_names.add(match.group(1))
            for match in re.finditer(r"config_setting\s*\(\s*name\s*=\s*\"([^\"]+)\"", content, re.DOTALL):
                config_names.add(match.group(1))
            for match in re.finditer(r"--define\s+([A-Za-z0-9_\-]+)=([A-Za-z0-9_\-]+)", content):
                add_option(
                    graph,
                    BuildOption(
                        name=f"DEFINE_{match.group(1).replace('-', '_').upper()}",
                        kind="string",
                        default=match.group(2),
                        description="Bazel --define variable",
                        defined_in=defined_in,
                        source="static",
                        confidence=0.7,
                        metadata={"evidence": [match.group(0)]},
                    ),
                )
        for config_name in sorted(config_names):
            add_option(
                graph,
                BuildOption(
                    name=f"CONFIG_{config_name.replace('-', '_').upper()}",
                    kind="bool",
                    description="Bazel named config",
                    defined_in=graph.entry_file or ".bazelrc",
                    source="static",
                    confidence=0.65,
                    metadata={"evidence": [config_name]},
                ),
            )
