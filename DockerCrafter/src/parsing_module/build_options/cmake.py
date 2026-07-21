from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from .base import BuildSystemAdapter
from .schema import BuildOption, BuildOptionGraph


class CMakeAdapter(BuildSystemAdapter):
    build_system_name = "CMake"

    @classmethod
    def supports(cls, build_system_name: str | None) -> bool:
        return build_system_name == cls.build_system_name

    def get_options_as_str(self, clean_build: bool = True, verbose: bool = False) -> str:
        try:
            with tempfile.TemporaryDirectory(prefix="cxxcrafter-cmake-") as build_dir:
                configure_cmd = [
                    "cmake",
                    "-S",
                    str(self.project_dir),
                    "-B",
                    build_dir,
                    "-LAH",
                ]
                result = subprocess.run(
                    configure_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
                if result.returncode != 0:
                    return output.strip() or "error: failed to query CMake options"
                return output.strip()
        except FileNotFoundError:
            return "error: cmake is not installed"
        except Exception as exc:
            return f"error: failed to query CMake options: {exc}"

    def build_option_graph(self) -> BuildOptionGraph:
        entry_path = self.get_entry_path() or self.project_dir / "CMakeLists.txt"
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=str(entry_path.relative_to(self.project_dir)) if entry_path.exists() else self.entry_file,
        )
        if not entry_path.exists():
            graph.warnings.append("CMakeLists.txt not found")
            return graph

        static_graph = self._build_static_graph(entry_path)
        runtime_graph = self._build_runtime_graph()
        graph = self._merge_graphs(graph, static_graph, runtime_graph)

        if not graph.options:
            graph.warnings.append("No explicit CMake options found via static parsing")

        return graph

    def _build_static_graph(self, entry_path: Path) -> BuildOptionGraph:
        graph = BuildOptionGraph(
            build_system=self.build_system_name,
            entry_file=str(entry_path.relative_to(self.project_dir)),
        )
        visited: set[Path] = set()
        self._parse_cmakelists_recursive(entry_path, graph, visited)
        return graph

    def _parse_cmakelists_recursive(
        self,
        entry_path: Path,
        graph: BuildOptionGraph,
        visited: set[Path],
    ) -> None:
        resolved_entry = entry_path.resolve()
        if resolved_entry in visited or not entry_path.exists():
            return
        visited.add(resolved_entry)

        content = entry_path.read_text(encoding="utf-8", errors="ignore")
        defined_in = str(entry_path.relative_to(self.project_dir))

        for match in re.finditer(
            r"option\s*\(\s*([A-Za-z0-9_]+)\s+\"([^\"]*)\"\s+(ON|OFF)\s*\)",
            content,
            re.IGNORECASE,
        ):
            name, description, default = match.groups()
            option = BuildOption(
                name=name,
                kind="bool",
                default=default,
                description=description,
                defined_in=defined_in,
                source="static",
                confidence=0.85,
                metadata={"evidence": [f"option({name} ... {default})"]},
            )
            self._merge_option_into_graph(graph, option)

        for match in re.finditer(
            r"set\s*\(\s*([A-Za-z0-9_]+)\s+\"?([^\)\n\"]+)\"?\s+CACHE\s+([A-Za-z]+)\s+\"([^\"]*)\"",
            content,
            re.IGNORECASE,
        ):
            name, default, kind, description = match.groups()
            option = BuildOption(
                name=name,
                kind=kind.lower(),
                default=default.strip(),
                description=description,
                defined_in=defined_in,
                source="static",
                confidence=0.8,
                metadata={"evidence": [f"set({name} ... CACHE {kind} ...)"]},
            )
            self._merge_option_into_graph(graph, option)

        self._extract_find_program_options(content, defined_in, graph)
        self._extract_cmake_dependent_options(content, defined_in, graph)
        self._extract_if_dependencies(content, graph)
        self._extract_conditional_edges(content, defined_in, graph)
        self._parse_included_modules(content, entry_path.parent, graph, visited)
        self._parse_subdirectories(content, entry_path.parent, graph, visited)

    def _extract_find_program_options(
        self,
        content: str,
        defined_in: str,
        graph: BuildOptionGraph,
    ) -> None:
        pattern = re.compile(
            r"find_program\s*\(\s*([A-Za-z0-9_]+)\s+(.+?)\bCACHE\s+([A-Za-z]+)(?:\s+\"([^\"]*)\")?",
            re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(content):
            name, args, kind, description = match.groups()
            evidence = " ".join(match.group(0).split())
            option = BuildOption(
                name=name,
                kind=kind.lower() if kind else "filepath",
                default="",
                description=description or "Path to a program found by find_program().",
                defined_in=defined_in,
                source="static",
                confidence=0.8,
                metadata={
                    "evidence": [evidence],
                    "program_names": self._extract_find_program_names(args),
                },
            )
            self._merge_option_into_graph(graph, option)

    @staticmethod
    def _extract_find_program_names(args: str) -> list[str]:
        tokens = re.findall(r'"([^"]+)"|([^\s\)]+)', args)
        values = [quoted or bare for quoted, bare in tokens]
        stop_words = {
            "HINTS", "PATHS", "ENV", "PATH_SUFFIXES", "DOC", "NO_DEFAULT_PATH",
            "NO_PACKAGE_ROOT_PATH", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH",
            "NO_SYSTEM_ENVIRONMENT_PATH", "NO_CMAKE_SYSTEM_PATH", "NO_CMAKE_INSTALL_PREFIX",
            "CMAKE_FIND_ROOT_PATH_BOTH", "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH",
            "REQUIRED", "OPTIONAL", "REGISTRY_VIEW", "VALIDATOR", "NAMES_PER_DIR",
        }
        if "NAMES" in values:
            values = values[values.index("NAMES") + 1 :]
        names: list[str] = []
        for value in values:
            if value.upper() in stop_words:
                break
            if value and value not in {"NAMES"}:
                names.append(value)
        return names

    def _parse_subdirectories(
        self,
        content: str,
        current_dir: Path,
        graph: BuildOptionGraph,
        visited: set[Path],
    ) -> None:
        pattern = re.compile(
            r"add_subdirectory\s*\(\s*(?:\"([^\"]+)\"|([^\s\)]+))",
            re.IGNORECASE,
        )
        for match in pattern.finditer(content):
            subdir = match.group(1) or match.group(2)
            if not subdir:
                continue
            normalized = subdir.strip()
            if normalized.startswith("${") or normalized.startswith("$<"):
                graph.warnings.append(
                    f"Skipped dynamic add_subdirectory target '{normalized}' in {current_dir.relative_to(self.project_dir)}"
                )
                continue
            subdir_path = (current_dir / normalized).resolve()
            child_cmakelists = subdir_path / "CMakeLists.txt"
            if child_cmakelists.exists() and self._is_within_project(child_cmakelists):
                self._parse_cmakelists_recursive(child_cmakelists, graph, visited)

    def _parse_included_modules(
        self,
        content: str,
        current_dir: Path,
        graph: BuildOptionGraph,
        visited: set[Path],
    ) -> None:
        pattern = re.compile(
            r"include\s*\(\s*(?:\"([^\"]+)\"|([^\s\)]+))",
            re.IGNORECASE,
        )
        for match in pattern.finditer(content):
            module_name = (match.group(1) or match.group(2) or "").strip()
            if not module_name or module_name.startswith("${") or module_name.startswith("$<"):
                continue
            candidates = []
            module_path = Path(module_name)
            if module_path.suffix == ".cmake":
                candidates.append((current_dir / module_path).resolve())
            else:
                candidates.append((current_dir / f"{module_name}.cmake").resolve())
                candidates.append((current_dir / module_name).resolve())
                candidates.append((self.project_dir / "cmake" / f"{module_name}.cmake").resolve())
                candidates.append((self.project_dir / "cmake" / module_name).resolve())
            for candidate in candidates:
                if candidate.exists() and self._is_within_project(candidate):
                    self._parse_cmakelists_recursive(candidate, graph, visited)
                    break

    def _build_runtime_graph(self) -> BuildOptionGraph:
        graph = BuildOptionGraph(build_system=self.build_system_name, entry_file=self.entry_file)
        output = self.get_options_as_str()
        if output.lower().startswith("error:"):
            graph.warnings.append(output)
            return graph

        pending_description = ""
        current_option: BuildOption | None = None
        for raw_line in output.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("//"):
                pending_description = line[2:].strip()
                continue
            match = re.match(r"^([A-Za-z0-9_]+):([A-Za-z_]+)=(.*)$", line)
            if not match:
                if current_option and line.startswith("Options:"):
                    choices = [item.strip() for item in line.split(":", 1)[1].split(",") if item.strip()]
                    current_option.choices = choices
                continue

            name, kind, default = match.groups()
            normalized_kind = kind.lower()
            current_option = BuildOption(
                name=name,
                kind=normalized_kind,
                default=default.strip(),
                description=pending_description,
                defined_in=self.entry_file or "runtime",
                source="runtime",
                confidence=0.7,
                metadata={"evidence": [line]},
            )
            graph.options[name] = current_option
            pending_description = ""
        return graph

    def _merge_graphs(
        self,
        base_graph: BuildOptionGraph,
        static_graph: BuildOptionGraph,
        runtime_graph: BuildOptionGraph,
    ) -> BuildOptionGraph:
        merged = BuildOptionGraph(
            build_system=base_graph.build_system,
            entry_file=base_graph.entry_file,
            warnings=[*static_graph.warnings, *runtime_graph.warnings],
        )
        for source_graph in (static_graph, runtime_graph):
            for node_id, node in source_graph.nodes.items():
                merged.nodes.setdefault(node_id, node)
            for edge in source_graph.edges:
                merged.add_edge(
                    edge.source,
                    edge.target,
                    edge.type,
                    condition=edge.condition,
                    defined_in=edge.defined_in,
                    confidence=edge.confidence,
                    metadata=edge.metadata,
                )

        option_names = set(static_graph.options) | set(runtime_graph.options)
        for name in sorted(option_names):
            static_option = static_graph.options.get(name)
            runtime_option = runtime_graph.options.get(name)
            if static_option and runtime_option:
                merged.options[name] = BuildOption(
                    name=name,
                    kind=static_option.kind or runtime_option.kind,
                    default=runtime_option.default or static_option.default,
                    description=runtime_option.description or static_option.description,
                    choices=runtime_option.choices or static_option.choices,
                    depends_on=sorted(set(static_option.depends_on) | set(runtime_option.depends_on)),
                    negative_depends_on=sorted(
                        set(static_option.negative_depends_on) | set(runtime_option.negative_depends_on)
                    ),
                    conflicts_with=sorted(set(static_option.conflicts_with) | set(runtime_option.conflicts_with)),
                    defined_in=static_option.defined_in or runtime_option.defined_in,
                    source="merged",
                    confidence=max(static_option.confidence, runtime_option.confidence),
                    metadata=self._merge_metadata(static_option.metadata, runtime_option.metadata),
                )
            elif static_option:
                merged.options[name] = static_option
            elif runtime_option:
                merged.options[name] = runtime_option

        return merged

    def _extract_cmake_dependent_options(
        self,
        content: str,
        defined_in: str,
        graph: BuildOptionGraph,
    ) -> None:
        pattern = re.compile(
            r"cmake_dependent_option\s*\(\s*([A-Za-z0-9_]+)\s+\"([^\"]*)\"\s+(ON|OFF)\s+\"([^\"]+)\"\s+(ON|OFF)\s*\)",
            re.IGNORECASE,
        )
        for match in pattern.finditer(content):
            name, description, default, dependency_expr, _ = match.groups()
            option = graph.options.get(name)
            if option is None:
                option = BuildOption(
                    name=name,
                    kind="bool",
                    default=default,
                    description=description,
                    defined_in=defined_in,
                    source="static",
                    confidence=0.9,
                    metadata={},
                )
                graph.options[name] = option
            option.depends_on = sorted(set(option.depends_on) | self._extract_option_refs(dependency_expr))
            for dependency in self._extract_option_refs(dependency_expr):
                graph.add_edge(
                    f"option:{name}",
                    f"option:{dependency}",
                    "depends_on",
                    condition=dependency_expr,
                    defined_in=defined_in,
                    confidence=0.9,
                    metadata={"evidence": f"cmake_dependent_option({name} ... \"{dependency_expr}\")"},
                )
            option.metadata = self._merge_metadata(
                option.metadata,
                {"evidence": [f"cmake_dependent_option({name} ... \"{dependency_expr}\")"]},
            )

    def _extract_if_dependencies(self, content: str, graph: BuildOptionGraph) -> None:
        stack: list[dict[str, set[str]]] = []
        for raw_line in content.splitlines():
            line = self._strip_comments(raw_line).strip()
            if not line:
                continue

            if_match = re.match(r"^if\s*\((.+)\)\s*$", line, re.IGNORECASE)
            elseif_match = re.match(r"^elseif\s*\((.+)\)\s*$", line, re.IGNORECASE)
            else_match = re.match(r"^else\s*(?:\(\s*\))?\s*$", line, re.IGNORECASE)
            endif_match = re.match(r"^endif\b", line, re.IGNORECASE)

            if if_match:
                stack.append(self._parse_condition_expr(if_match.group(1)))
                continue
            if elseif_match:
                if stack:
                    stack.pop()
                stack.append(self._parse_condition_expr(elseif_match.group(1)))
                continue
            if else_match:
                if stack:
                    stack[-1] = self._invert_condition(stack[-1])
                continue
            if endif_match:
                if stack:
                    stack.pop()
                continue

            option_match = re.search(r"\boption\s*\(\s*([A-Za-z0-9_]+)\b", line, re.IGNORECASE)
            if not option_match:
                option_match = re.search(r"\bset\s*\(\s*([A-Za-z0-9_]+)\b.+\bCACHE\b", line, re.IGNORECASE)
            if not option_match:
                option_match = re.search(r"\bfind_program\s*\(\s*([A-Za-z0-9_]+)\b.+\bCACHE\b", line, re.IGNORECASE)
            if not option_match:
                continue

            option_name = option_match.group(1)
            option = graph.options.get(option_name)
            if option is None:
                continue

            parent_deps = set()
            negative_parent_deps = set()
            for condition in stack:
                parent_deps |= condition["positive"]
                negative_parent_deps |= condition["negative"]

            parent_deps.discard(option_name)
            negative_parent_deps.discard(option_name)
            if parent_deps:
                option.depends_on = sorted(set(option.depends_on) | parent_deps)
                evidence = [f"conditional definition under if(): {','.join(sorted(parent_deps))}"]
                option.metadata = self._merge_metadata(option.metadata, {"evidence": evidence})
                for dependency in parent_deps:
                    graph.add_edge(
                        f"option:{option_name}",
                        f"option:{dependency}",
                        "conditioned_by",
                        condition=dependency,
                        confidence=0.75,
                        metadata={"evidence": evidence[0]},
                    )
            if negative_parent_deps:
                option.negative_depends_on = sorted(set(option.negative_depends_on) | negative_parent_deps)
                option.conflicts_with = sorted(set(option.conflicts_with) | negative_parent_deps)
                evidence = [f"conditional negative guard under if(): {','.join(sorted(negative_parent_deps))}"]
                option.metadata = self._merge_metadata(option.metadata, {"evidence": evidence})
                for dependency in negative_parent_deps:
                    graph.add_edge(
                        f"option:{option_name}",
                        f"option:{dependency}",
                        "conflicts_with",
                        condition=f"NOT {dependency}",
                        confidence=0.75,
                        metadata={"evidence": evidence[0]},
                    )

    def _extract_conditional_edges(self, content: str, defined_in: str, graph: BuildOptionGraph) -> None:
        stack: list[dict[str, set[str] | str]] = []
        for raw_line in content.splitlines():
            line = self._strip_comments(raw_line).strip()
            if not line:
                continue

            if_match = re.match(r"^if\s*\((.+)\)\s*$", line, re.IGNORECASE)
            elseif_match = re.match(r"^elseif\s*\((.+)\)\s*$", line, re.IGNORECASE)
            else_match = re.match(r"^else\s*(?:\(\s*\))?\s*$", line, re.IGNORECASE)
            endif_match = re.match(r"^endif\b", line, re.IGNORECASE)

            if if_match:
                stack.append(self._condition_frame(if_match.group(1)))
                continue
            if elseif_match:
                if stack:
                    stack.pop()
                stack.append(self._condition_frame(elseif_match.group(1)))
                continue
            if else_match:
                if stack:
                    inverted = self._invert_condition(
                        {
                            "positive": set(stack[-1]["positive"]),
                            "negative": set(stack[-1]["negative"]),
                        }
                    )
                    stack[-1] = {
                        "expression": f"ELSE of ({stack[-1]['expression']})",
                        "positive": inverted["positive"],
                        "negative": inverted["negative"],
                    }
                continue
            if endif_match:
                if stack:
                    stack.pop()
                continue

            positive_options, negative_options, condition = self._active_condition(stack)
            self._extract_find_package_edges(line, defined_in, graph, positive_options, negative_options, condition)
            self._extract_subdirectory_edges(line, defined_in, graph, positive_options, negative_options, condition)
            self._extract_target_edges(line, defined_in, graph, positive_options, negative_options, condition)
            self._extract_target_link_edges(line, defined_in, graph, positive_options, negative_options, condition)

    def _extract_find_package_edges(
        self,
        line: str,
        defined_in: str,
        graph: BuildOptionGraph,
        positive_options: set[str],
        negative_options: set[str],
        condition: str,
    ) -> None:
        match = re.match(r"find_package\s*\(\s*([A-Za-z0-9_:+.-]+)", line, re.IGNORECASE)
        if not match:
            return
        package = match.group(1)
        package_node = f"package:{package}"
        graph.add_node(package_node, "package", package, defined_in=defined_in, metadata={"evidence": line})
        for option in positive_options:
            self._add_option_resource_edge(graph, option, package_node, "requires", condition, defined_in, line)
        for option in negative_options:
            self._add_option_resource_edge(graph, option, package_node, "disables_requirement", condition, defined_in, line)

    def _extract_subdirectory_edges(
        self,
        line: str,
        defined_in: str,
        graph: BuildOptionGraph,
        positive_options: set[str],
        negative_options: set[str],
        condition: str,
    ) -> None:
        match = re.match(r"add_subdirectory\s*\(\s*(?:\"([^\"]+)\"|([^\s\)]+))", line, re.IGNORECASE)
        if not match:
            return
        subdir = (match.group(1) or match.group(2) or "").strip()
        if not subdir or subdir.startswith("${"):
            return
        node_id = f"subdir:{subdir}"
        graph.add_node(node_id, "subdir", subdir, defined_in=defined_in, metadata={"evidence": line})
        for option in positive_options:
            self._add_option_resource_edge(graph, option, node_id, "enables", condition, defined_in, line)
        for option in negative_options:
            self._add_option_resource_edge(graph, option, node_id, "disables", condition, defined_in, line)

    def _extract_target_edges(
        self,
        line: str,
        defined_in: str,
        graph: BuildOptionGraph,
        positive_options: set[str],
        negative_options: set[str],
        condition: str,
    ) -> None:
        match = re.match(r"add_(?:library|executable)\s*\(\s*([A-Za-z0-9_:+.-]+)", line, re.IGNORECASE)
        if not match:
            return
        target = match.group(1)
        target_node = f"target:{target}"
        graph.add_node(target_node, "target", target, defined_in=defined_in, metadata={"evidence": line})
        for option in positive_options:
            self._add_option_resource_edge(graph, option, target_node, "enables", condition, defined_in, line)
        for option in negative_options:
            self._add_option_resource_edge(graph, option, target_node, "disables", condition, defined_in, line)

    def _extract_target_link_edges(
        self,
        line: str,
        defined_in: str,
        graph: BuildOptionGraph,
        positive_options: set[str],
        negative_options: set[str],
        condition: str,
    ) -> None:
        match = re.match(r"target_link_libraries\s*\(\s*([A-Za-z0-9_:+.-]+)\s+(.+)\)\s*$", line, re.IGNORECASE)
        if not match:
            return
        target, libs_expr = match.groups()
        target_node = f"target:{target}"
        graph.add_node(target_node, "target", target, defined_in=defined_in, metadata={"evidence": line})
        for option in positive_options:
            self._add_option_resource_edge(graph, option, target_node, "configures", condition, defined_in, line)
        for option in negative_options:
            self._add_option_resource_edge(graph, option, target_node, "disables_config", condition, defined_in, line)

        for lib in self._extract_link_items(libs_expr):
            lib_node = f"link:{lib}"
            graph.add_node(lib_node, "link_library", lib, defined_in=defined_in, metadata={"evidence": line})
            graph.add_edge(
                target_node,
                lib_node,
                "links_to",
                condition=condition,
                defined_in=defined_in,
                confidence=0.65,
                metadata={"evidence": line},
            )

    def _add_option_resource_edge(
        self,
        graph: BuildOptionGraph,
        option: str,
        target: str,
        edge_type: str,
        condition: str,
        defined_in: str,
        evidence: str,
    ) -> None:
        graph.add_edge(
            f"option:{option}",
            target,
            edge_type,
            condition=condition,
            defined_in=defined_in,
            confidence=0.75,
            metadata={"evidence": evidence},
        )

    def _condition_frame(self, expression: str) -> dict[str, set[str] | str]:
        parsed = self._parse_condition_expr(expression)
        return {
            "expression": expression,
            "positive": parsed["positive"],
            "negative": parsed["negative"],
        }

    @staticmethod
    def _active_condition(stack: list[dict[str, set[str] | str]]) -> tuple[set[str], set[str], str]:
        positive: set[str] = set()
        negative: set[str] = set()
        expressions: list[str] = []
        for frame in stack:
            positive |= set(frame["positive"])
            negative |= set(frame["negative"])
            expression = str(frame.get("expression") or "")
            if expression:
                expressions.append(expression)
        return positive, negative, " AND ".join(expressions)

    @staticmethod
    def _extract_link_items(expression: str) -> list[str]:
        ignored = {
            "PUBLIC", "PRIVATE", "INTERFACE", "LINK_PUBLIC", "LINK_PRIVATE",
            "debug", "optimized", "general",
        }
        items = []
        for token in re.findall(r"[A-Za-z0-9_:+.-]+", expression):
            if token in ignored or token.upper() in ignored:
                continue
            if token in {"$"} or token.startswith("BUILD_INTERFACE"):
                continue
            items.append(token)
        return list(dict.fromkeys(items))

    @staticmethod
    def _extract_option_refs(expression: str) -> set[str]:
        keywords = {
            "AND", "OR", "NOT", "ON", "OFF", "TRUE", "FALSE", "BOOL",
            "EQUAL", "EXISTS", "DEFINED", "STREQUAL", "VERSION_LESS",
            "VERSION_GREATER", "LESS", "GREATER", "MATCHES",
        }
        refs = set()
        for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expression):
            if token.upper() in keywords:
                continue
            if token.startswith("CMAKE_"):
                continue
            refs.add(token)
        return refs

    def _parse_condition_expr(self, expression: str) -> dict[str, set[str]]:
        positive = self._extract_option_refs(expression)
        negative = set()
        for match in re.finditer(r"\bNOT\s+([A-Za-z_][A-Za-z0-9_]*)\b", expression, re.IGNORECASE):
            token = match.group(1)
            if token.startswith("CMAKE_"):
                continue
            negative.add(token)
            positive.discard(token)
        return {"positive": positive, "negative": negative}

    @staticmethod
    def _invert_condition(condition: dict[str, set[str]]) -> dict[str, set[str]]:
        return {
            "positive": set(condition["negative"]),
            "negative": set(condition["positive"]),
        }

    @staticmethod
    def _strip_comments(line: str) -> str:
        return line.split("#", 1)[0]

    @staticmethod
    def _merge_metadata(*metadata_items: dict) -> dict:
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

    def _merge_option_into_graph(self, graph: BuildOptionGraph, candidate: BuildOption) -> None:
        existing = graph.options.get(candidate.name)
        if existing is None:
            graph.options[candidate.name] = candidate
            return

        graph.options[candidate.name] = BuildOption(
            name=candidate.name,
            kind=existing.kind or candidate.kind,
            default=existing.default or candidate.default,
            description=existing.description or candidate.description,
            choices=existing.choices or candidate.choices,
            depends_on=sorted(set(existing.depends_on) | set(candidate.depends_on)),
            negative_depends_on=sorted(set(existing.negative_depends_on) | set(candidate.negative_depends_on)),
            conflicts_with=sorted(set(existing.conflicts_with) | set(candidate.conflicts_with)),
            defined_in=existing.defined_in or candidate.defined_in,
            source="static",
            confidence=max(existing.confidence, candidate.confidence),
            metadata=self._merge_metadata(existing.metadata, candidate.metadata),
        )

    def _is_within_project(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.project_dir.resolve())
            return True
        except ValueError:
            return False
