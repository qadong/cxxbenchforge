from __future__ import annotations

import subprocess
from pathlib import Path

from .base import BuildSystemAdapter
from .helpers import add_option, find_option_refs, normalize_rel_path, parse_help_to_graph
from .schema import BuildOption, BuildOptionGraph


class SimpleFileAdapter(BuildSystemAdapter):
    build_system_name = "Generic"
    help_command: list[str] | None = None
    option_patterns: tuple[tuple[str, str], ...] = ()
    relation_patterns: tuple[tuple[str, str], ...] = ()

    @classmethod
    def supports(cls, build_system_name: str | None) -> bool:
        return build_system_name == cls.build_system_name

    def get_options_as_str(self, clean_build: bool = True, verbose: bool = False) -> str:
        if not self.help_command:
            return "error: no runtime help command configured"
        try:
            result = subprocess.run(
                self.help_command,
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
            if result.returncode not in (0, 1, 2):
                return output.strip() or f"error: failed to query {self.build_system_name} options"
            return output.strip()
        except FileNotFoundError:
            return f"error: {' '.join(self.help_command[:1])} is not installed"
        except Exception as exc:
            return f"error: failed to query {self.build_system_name} options: {exc}"

    def build_option_graph(self) -> BuildOptionGraph:
        entry_path = self.get_entry_path()
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry_path) if entry_path and entry_path.exists() else self.entry_file,
        )
        if entry_path and entry_path.exists():
            content = entry_path.read_text(encoding="utf-8", errors="ignore")
            self._parse_static_content(content, entry_path, graph)
        else:
            graph.warnings.append(f"{self.build_system_name} entry file not found")

        runtime_graph = parse_help_to_graph(self.get_options_as_str(), self.build_system_name, graph.entry_file)
        graph.warnings.extend(runtime_graph.warnings)
        for option in runtime_graph.options.values():
            add_option(graph, option)
        return graph

    def _parse_static_content(self, content: str, entry_path: Path, graph: BuildOptionGraph) -> None:
        defined_in = normalize_rel_path(self.project_dir, entry_path)
        for pattern, kind in self.option_patterns:
            import re

            for match in re.finditer(pattern, content, re.IGNORECASE | re.MULTILINE):
                name = match.group("name")
                description = (match.groupdict().get("description") or "").strip()
                default = (match.groupdict().get("default") or "").strip()
                option = BuildOption(
                    name=name.replace("-", "_").upper(),
                    kind=kind,
                    default=default,
                    description=description,
                    defined_in=defined_in,
                    source="static",
                    confidence=0.7,
                    metadata={"evidence": [match.group(0).strip()]},
                )
                add_option(graph, option)

        for trigger_pattern, target_pattern in self.relation_patterns:
            self._apply_relation_pattern(content, trigger_pattern, target_pattern, graph)

    def _apply_relation_pattern(self, content: str, trigger_pattern: str, target_pattern: str, graph: BuildOptionGraph) -> None:
        import re

        triggers: list[set[str]] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            trigger_match = re.search(trigger_pattern, line, re.IGNORECASE)
            if trigger_match:
                triggers.append(find_option_refs(trigger_match.group(1)))
                continue
            target_match = re.search(target_pattern, line, re.IGNORECASE)
            if target_match:
                option_name = target_match.group("name").replace("-", "_").upper()
                option = graph.options.get(option_name)
                if option is None:
                    continue
                parents = set().union(*triggers) if triggers else set()
                parents.discard(option_name)
                if parents:
                    option.depends_on = sorted(set(option.depends_on) | parents)
            if re.match(r"^(endif|end|fi)\b", line, re.IGNORECASE):
                if triggers:
                    triggers.pop()
