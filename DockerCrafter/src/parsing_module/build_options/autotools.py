from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .base import BuildSystemAdapter
from .helpers import add_option, find_option_refs, merge_graphs, normalize_rel_path, parse_help_to_graph
from .schema import BuildOption, BuildOptionGraph


class AutotoolsAdapter(BuildSystemAdapter):
    build_system_name = "Autotools"

    @classmethod
    def supports(cls, build_system_name: str | None) -> bool:
        return build_system_name == cls.build_system_name

    def get_options_as_str(self, clean_build: bool = True, verbose: bool = False) -> str:
        configure_path = self.get_entry_path() or self.project_dir / "configure"
        if not configure_path.exists():
            return "error: configure script not found"

        try:
            result = subprocess.run(
                [str(configure_path), "--help"],
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
            if result.returncode not in (0, 1):
                return output.strip() or "error: failed to query Autotools options"
            return output.strip()
        except PermissionError:
            return "error: configure script is not executable"
        except Exception as exc:
            return f"error: failed to query Autotools options: {exc}"

    def build_option_graph(self) -> BuildOptionGraph:
        entry_path = self._resolve_entry_path()
        static_graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=normalize_rel_path(self.project_dir, entry_path) if entry_path and entry_path.exists() else self.entry_file,
        )
        if not entry_path or not entry_path.exists():
            static_graph.warnings.append("configure.ac/configure.in not found")
            return static_graph

        content = entry_path.read_text(encoding="utf-8", errors="ignore")
        defined_in = normalize_rel_path(self.project_dir, entry_path)

        enable_pattern = re.compile(
            r"AC_ARG_ENABLE\s*\(\s*\[?([A-Za-z0-9_\-]+)\]?\s*,\s*\[?(.+?)\]?\s*(?:,|\))",
            re.DOTALL,
        )
        with_pattern = re.compile(
            r"AC_ARG_WITH\s*\(\s*\[?([A-Za-z0-9_\-]+)\]?\s*,\s*\[?(.+?)\]?\s*(?:,|\))",
            re.DOTALL,
        )

        for pattern, prefix in ((enable_pattern, "enable"), (with_pattern, "with")):
            for match in pattern.finditer(content):
                raw_name, raw_desc = match.groups()
                name = f"{prefix}_{raw_name.replace('-', '_')}"
                kind = "bool" if prefix == "enable" else "string"
                add_option(
                    static_graph,
                    BuildOption(
                    name=name,
                    kind=kind,
                    default="",
                    description=self._normalize_m4_text(raw_desc),
                    defined_in=defined_in,
                    source="static",
                    confidence=0.75,
                    metadata={
                        "macro": f"AC_ARG_{prefix.upper()}",
                        "raw_name": raw_name,
                        "evidence": [match.group(0).strip()],
                    },
                ),
                )

        self._extract_as_if_dependencies(content, static_graph)
        if not static_graph.options:
            static_graph.warnings.append("No explicit Autotools options found via static parsing")

        runtime_graph = parse_help_to_graph(self.get_options_as_str(), self.build_system_name, static_graph.entry_file)
        return merge_graphs(static_graph, runtime_graph)

    def _resolve_entry_path(self) -> Path | None:
        if self.entry_file:
            path = self.project_dir / self.entry_file
            if path.exists():
                return path
        for candidate in ("configure.ac", "configure.in"):
            path = self.project_dir / candidate
            if path.exists():
                return path
        return None

    @staticmethod
    def _normalize_m4_text(text: str) -> str:
        text = text.replace("[", " ").replace("]", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip().rstrip(",")

    def _extract_as_if_dependencies(self, content: str, graph: BuildOptionGraph) -> None:
        stack: list[dict[str, set[str]]] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if_match = re.search(r"AS_IF\s*\(\s*\[([^\]]+)\]", line)
            if if_match:
                stack.append(self._parse_condition_expr(if_match.group(1)))
                continue
            if line.startswith("])") or line.startswith("])],"):
                if stack:
                    stack.pop()
                continue

            macro_match = re.search(r"AC_ARG_(ENABLE|WITH)\s*\(\s*\[?([A-Za-z0-9_\-]+)\]?", line)
            if not macro_match:
                continue
            prefix, raw_name = macro_match.groups()
            option_name = f"{prefix.lower()}_{raw_name.replace('-', '_')}"
            option = graph.options.get(option_name)
            if option is None:
                continue
            positive = set()
            negative = set()
            for item in stack:
                positive |= item["positive"]
                negative |= item["negative"]
            if positive:
                option.depends_on = sorted(set(option.depends_on) | positive)
            if negative:
                option.negative_depends_on = sorted(set(option.negative_depends_on) | negative)
                option.conflicts_with = sorted(set(option.conflicts_with) | negative)

    def _parse_condition_expr(self, expression: str) -> dict[str, set[str]]:
        positive = set()
        negative = set()
        for match in re.finditer(r"(enable|with)_([A-Za-z0-9_]+)", expression):
            token = f"{match.group(1)}_{match.group(2)}"
            if re.search(rf"!\s*{re.escape(match.group(0))}|test\s+x\$\{{?{re.escape(match.group(0))}\}}?\s*=\s*xno", expression):
                negative.add(token)
            else:
                positive.add(token)
        if not positive and not negative:
            positive = {ref.lower() for ref in find_option_refs(expression, ignore_prefixes=())}
        return {"positive": positive, "negative": negative}
