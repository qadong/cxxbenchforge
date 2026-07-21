from __future__ import annotations

import re

from .generic import SimpleFileAdapter
from .helpers import add_option, normalize_rel_path
from .schema import BuildOption, BuildOptionGraph


class Premake5Adapter(SimpleFileAdapter):
    build_system_name = "Premake5"
    help_command = ["premake5", "--help"]

    def build_option_graph(self) -> BuildOptionGraph:
        entry = self.get_entry_path() or self.project_dir / "premake5.lua"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry) if entry.exists() else self.entry_file,
        )
        if entry.exists():
            content = entry.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(
                r"newoption\s*\{\s*trigger\s*=\s*\"(?P<name>[^\"]+)\".*?(?:description\s*=\s*\"(?P<description>[^\"]*)\")?.*?\}",
                content,
                re.DOTALL,
            ):
                add_option(
                    graph,
                    BuildOption(
                        name=match.group("name").replace("-", "_").upper(),
                        kind="string",
                        description=(match.group("description") or "").strip(),
                        defined_in=graph.entry_file or "premake5.lua",
                        source="static",
                        confidence=0.8,
                        metadata={"evidence": [match.group(0).strip()]},
                    ),
                )
        else:
            graph.warnings.append("premake5.lua not found")
        return graph
