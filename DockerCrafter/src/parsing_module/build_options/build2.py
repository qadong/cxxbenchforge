from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path
from .schema import BuildOption, BuildOptionGraph


class Build2Adapter(SimpleFileAdapter):
    build_system_name = "Build2"
    help_command = ["b", "--help"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path() or self.project_dir / "manifest"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry.exists() else self.entry_file,
        )
        if entry.exists():
            content = entry.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(r"^(?P<name>[a-z][a-z0-9_\-]+)\s*:\s*(?P<default>.+)$", content, re.MULTILINE):
                add_option(
                    graph,
                    BuildOption(
                        name=match.group("name").replace("-", "_").upper(),
                        kind="string",
                        default=match.group("default").strip(),
                        description="Build2 manifest field",
                        defined_in=graph.entry_file or "manifest",
                        source="static",
                        confidence=0.5,
                        metadata={"evidence": [match.group(0).strip()]},
                    ),
                )
        else:
            graph.warnings.append("manifest not found")
        return graph
