from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path
from .schema import BuildOption, BuildOptionGraph


class NinjaAdapter(SimpleFileAdapter):
    build_system_name = "Ninja"
    help_command = ["ninja", "-h"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path() or self.project_dir / "build.ninja"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry.exists() else self.entry_file,
        )
        if entry.exists():
            content = entry.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(r"^\s*(?P<name>[A-Z][A-Z0-9_]+)\s*=\s*(?P<default>.+)$", content, re.MULTILINE):
                add_option(
                    graph,
                    BuildOption(
                        name=match.group("name"),
                        kind="string",
                        default=match.group("default").strip(),
                        description="Ninja variable",
                        defined_in=graph.entry_file or "build.ninja",
                        source="static",
                        confidence=0.55,
                        metadata={"evidence": [match.group(0).strip()]},
                    ),
                )
        else:
            graph.warnings.append("build.ninja not found")
        return graph
