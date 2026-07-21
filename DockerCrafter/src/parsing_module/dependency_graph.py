from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tools.ccscanner.ccscanner.scanner import scanner


@dataclass
class ProviderCandidate:
    name: str
    package_manager: str = "apt"
    os: str = "ubuntu"
    os_version: str = "22.04"
    confidence: float = 0.65
    source: str = "static-provider-map"
    provides: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class DependencyRequirement:
    id: str
    name: str
    ecosystem: str
    version: str | None = None
    operator: str | None = None
    required: bool = True
    source: str = ""
    evidence: str = ""
    confidence: float = 0.7
    providers: list[ProviderCandidate] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    condition_status: str = "unknown"


APT_PROVIDER_MAP: dict[str, list[ProviderCandidate]] = {
    "qt6widgets": [
        ProviderCandidate("qt6-base-dev", confidence=0.95, provides=["Qt6WidgetsConfig.cmake"]),
    ],
    "qt6gui": [
        ProviderCandidate("qt6-base-dev", confidence=0.9, provides=["Qt6GuiConfig.cmake"]),
    ],
    "qt6guiprivate": [
        ProviderCandidate("qt6-base-private-dev", confidence=0.8),
    ],
    "qt6core": [
        ProviderCandidate("qt6-base-dev", confidence=0.9, provides=["Qt6CoreConfig.cmake"]),
    ],
    "qt6test": [
        ProviderCandidate("qt6-base-dev", confidence=0.85, provides=["Qt6TestConfig.cmake"]),
    ],
    "qt6svg": [
        ProviderCandidate("libqt6svg6-dev", confidence=0.95, provides=["Qt6SvgConfig.cmake"]),
    ],
    "qt6linguisttools": [
        ProviderCandidate("qt6-tools-dev-tools", confidence=0.85, provides=["Qt6LinguistToolsConfig.cmake"]),
        ProviderCandidate("qt6-tools-dev", confidence=0.75),
    ],
    "qt6waylandscanner": [
        ProviderCandidate("qt6-wayland-dev-tools", confidence=0.85, provides=["Qt6WaylandScannerConfig.cmake"]),
    ],
    "qt6waylandclient": [
        ProviderCandidate("qt6-wayland-dev", confidence=0.85, provides=["Qt6WaylandClientConfig.cmake"]),
    ],
    "qt6keychain": [
        ProviderCandidate("qtkeychain-qt6-dev", confidence=0.75, provides=["Qt6KeychainConfig.cmake"]),
        ProviderCandidate("libqt6keychain-dev", confidence=0.45),
    ],
    "qca-qt6": [
        ProviderCandidate("libqca-qt6-2-dev", confidence=0.8),
    ],
    "qt5widgets": [
        ProviderCandidate("qtbase5-dev", confidence=0.95, provides=["Qt5WidgetsConfig.cmake"]),
    ],
    "qt5gui": [
        ProviderCandidate("qtbase5-dev", confidence=0.9, provides=["Qt5GuiConfig.cmake"]),
    ],
    "qt5guiprivate": [
        ProviderCandidate("qtbase5-private-dev", confidence=0.8),
    ],
    "qt5core": [
        ProviderCandidate("qtbase5-dev", confidence=0.9, provides=["Qt5CoreConfig.cmake"]),
    ],
    "qt5test": [
        ProviderCandidate("qtbase5-dev", confidence=0.85, provides=["Qt5TestConfig.cmake"]),
    ],
    "qt5x11extras": [
        ProviderCandidate("libqt5x11extras5-dev", confidence=0.95, provides=["Qt5X11ExtrasConfig.cmake"]),
    ],
    "qt5svg": [
        ProviderCandidate("libqt5svg5-dev", confidence=0.95, provides=["Qt5SvgConfig.cmake"]),
    ],
    "qt5linguisttools": [
        ProviderCandidate("qttools5-dev-tools", confidence=0.85),
        ProviderCandidate("qttools5-dev", confidence=0.75),
    ],
    "qt5waylandclient": [
        ProviderCandidate("libqt5waylandclient5-dev", confidence=0.85),
    ],
    "qtwaylandscanner": [
        ProviderCandidate("qtwayland5-dev-tools", confidence=0.8),
        ProviderCandidate("qt6-wayland-dev-tools", confidence=0.7),
    ],
    "qtwayland5": [
        ProviderCandidate("qtwayland5", confidence=0.75),
    ],
    "qtwayland5devtools": [
        ProviderCandidate("qtwayland5-dev-tools", confidence=0.85),
    ],
    "qt5keychain": [
        ProviderCandidate("qtkeychain-qt5-dev", confidence=0.7),
        ProviderCandidate("libqt5keychain-dev", confidence=0.35),
    ],
    "qca-qt5": [
        ProviderCandidate("libqca-qt5-2-dev", confidence=0.8),
        ProviderCandidate("qca-qt5-2-dev", confidence=0.45),
    ],
    "kf5notifications": [
        ProviderCandidate("libkf5notifications-dev", confidence=0.9),
    ],
    "kf6notifications": [
        ProviderCandidate("libkf6notifications-dev", confidence=0.75),
    ],
    "boost": [
        ProviderCandidate("libboost-dev", confidence=0.75),
    ],
    "gtest": [
        ProviderCandidate("libgtest-dev", confidence=0.85),
    ],
    "gmock": [
        ProviderCandidate("libgmock-dev", confidence=0.85),
    ],
    "ecm": [
        ProviderCandidate("extra-cmake-modules", confidence=0.9),
    ],
    "ld.lld": [
        ProviderCandidate("lld", confidence=0.85, provides=["ld.lld"]),
    ],
    "lld": [
        ProviderCandidate("lld", confidence=0.85, provides=["ld.lld"]),
    ],
    "llc": [
        ProviderCandidate("llvm-dev", confidence=0.75, provides=["llc"]),
        ProviderCandidate("llvm", confidence=0.65, provides=["llc"]),
    ],
    "opt": [
        ProviderCandidate("llvm-dev", confidence=0.75, provides=["opt"]),
        ProviderCandidate("llvm", confidence=0.65, provides=["opt"]),
    ],
}


def build_dependency_graph(
    project_dir: str,
    *,
    option_graph: dict[str, Any] | None = None,
    ubuntu_version: str = "22.04",
) -> dict[str, Any]:
    requirements = _collect_requirements(project_dir, ubuntu_version=ubuntu_version)
    _add_find_program_requirements(
        requirements,
        option_graph or {},
        ubuntu_version=ubuntu_version,
    )
    _add_resolved_cmake_requirements(
        requirements,
        project_dir,
        option_graph or {},
        ubuntu_version=ubuntu_version,
    )
    _attach_cmake_conditions(requirements, project_dir, option_graph or {})
    option_edges = _infer_option_dependency_edges(option_graph or {}, requirements)
    warnings: list[str] = []
    if not requirements:
        warnings.append("No dependency requirements were extracted by ccscanner.")

    return {
        "schema_version": 1,
        "project_dir": project_dir,
        "ubuntu_version": ubuntu_version,
        "requirements": [requirement_to_dict(req) for req in requirements],
        "edges": option_edges,
        "warnings": warnings,
        "llm_summary": summarize_dependency_graph_for_llm(requirements, option_edges),
    }


def enrich_compile_option_graph(
    option_graph: dict[str, Any],
    dependency_graph: dict[str, Any],
) -> dict[str, Any]:
    enriched = dict(option_graph)
    nodes = dict(enriched.get("nodes") or {})
    edges = list(enriched.get("edges") or [])

    for req in dependency_graph.get("requirements", []):
        req_id = req["id"]
        nodes[req_id] = {
            "id": req_id,
            "type": "dependency_requirement",
            "name": req["name"],
            "defined_in": req.get("source", ""),
            "metadata": {
                "ecosystem": req.get("ecosystem"),
                "version": req.get("version"),
                "operator": req.get("operator"),
                "required": req.get("required"),
                "confidence": req.get("confidence"),
                "evidence": req.get("evidence"),
                "conditions": req.get("conditions", []),
                "condition_status": req.get("condition_status", "unknown"),
            },
        }
        for provider in req.get("providers", []):
            provider_id = _provider_id(provider)
            nodes[provider_id] = {
                "id": provider_id,
                "type": "provider_candidate",
                "name": provider["name"],
                "defined_in": "",
                "metadata": provider,
            }
            edges.append(
                {
                    "source": req_id,
                    "target": provider_id,
                    "type": "provided_by",
                    "condition": "",
                    "defined_in": req.get("source", ""),
                    "confidence": provider.get("confidence", 0.65),
                    "metadata": {
                        "package_manager": provider.get("package_manager"),
                        "os": provider.get("os"),
                        "os_version": provider.get("os_version"),
                    },
                }
            )

    edges.extend(dependency_graph.get("edges") or [])
    enriched["nodes"] = dict(sorted(nodes.items()))
    enriched["edges"] = _dedupe_edges(edges)
    enriched["dependency_graph"] = dependency_graph
    return enriched


def summarize_dependency_graph_for_llm(
    requirements: list[DependencyRequirement],
    option_edges: list[dict[str, Any]],
    *,
    limit: int = 24,
) -> list[dict[str, Any]]:
    option_by_dep = {}
    for edge in option_edges:
        if edge.get("type") == "requires_dependency":
            option_by_dep.setdefault(edge.get("target"), []).append(edge.get("source"))

    rows = []
    for req in sorted(requirements, key=_requirement_sort_key):
        if _is_unresolved_dependency_name(req.name) and not req.providers:
            continue
        if not req.providers and req.condition_status == "inactive_by_default":
            continue
        if _has_active_qt6_alternative(req, requirements):
            continue
        rows.append(
            {
                "requirement": req.name,
                "ecosystem": req.ecosystem,
                "version": req.version,
                "operator": req.operator,
                "required": req.required,
                "activated_by_options": option_by_dep.get(req.id, []),
                "conditions": req.conditions,
                "condition_status": req.condition_status,
                "provider_candidates": [
                    {
                        "name": provider.name,
                        "package_manager": provider.package_manager,
                        "confidence": provider.confidence,
                        "provides": provider.provides,
                    }
                    for provider in sorted(req.providers, key=lambda item: -item.confidence)[:4]
                ],
                "evidence": req.evidence[:500],
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _has_active_qt6_alternative(req: DependencyRequirement, requirements: list[DependencyRequirement]) -> bool:
    if req.condition_status != "unknown":
        return False
    name = req.name.lower()
    if "qt5" not in name:
        return False
    qt6_name = name.replace("qt5", "qt6")
    if req.ecosystem == "control" and any(
        "qt6" in other.name.lower() and other.condition_status == "active_by_default"
        for other in requirements
    ):
        return True
    return any(
        other.name.lower() == qt6_name and other.condition_status == "active_by_default"
        for other in requirements
    )


def _collect_requirements(project_dir: str, *, ubuntu_version: str) -> list[DependencyRequirement]:
    by_key: dict[tuple[str, str, str | None, str | None], DependencyRequirement] = {}
    for extractor in scanner(project_dir).extractors:
        extractor_type = extractor.get("type") or "unknown"
        for dep in extractor.get("deps", []):
            if dep.get("confidence") != "High":
                continue
            name = str(dep.get("depname") or "").strip()
            if not name:
                continue
            normalized_name = _normalize_dependency_name(name)
            version = _clean(dep.get("version"))
            operator = _clean(dep.get("version_op"))
            key = (extractor_type, normalized_name, version, operator)
            existing = by_key.get(key)
            evidence = str(dep.get("context") or "")
            source = str(dep.get("extractor_type") or extractor_type)
            if existing:
                if evidence and evidence not in existing.evidence:
                    existing.evidence = (existing.evidence + "\n" + evidence).strip()
                continue
            providers = _provider_candidates(normalized_name, ubuntu_version=ubuntu_version)
            by_key[key] = DependencyRequirement(
                id=f"dep:{_safe_id(normalized_name)}",
                name=normalized_name,
                ecosystem=extractor_type,
                version=version,
                operator=operator,
                required=_is_required_dependency(dep),
                source=source,
                evidence=evidence,
                confidence=_confidence_score(dep.get("confidence")),
                providers=providers,
            )
    return list(by_key.values())


def _attach_cmake_conditions(
    requirements: list[DependencyRequirement],
    project_dir: str,
    option_graph: dict[str, Any],
) -> None:
    conditions_by_name = _collect_cmake_requirement_conditions(project_dir)
    options = option_graph.get("options") or {}
    for req in requirements:
        conditions = conditions_by_name.get(_normalize_token(req.name), [])
        if not conditions:
            continue
        req.conditions = conditions
        req.condition_status = _condition_status(conditions, options)


def _add_resolved_cmake_requirements(
    requirements: list[DependencyRequirement],
    project_dir: str,
    option_graph: dict[str, Any],
    *,
    ubuntu_version: str,
) -> None:
    existing = {(_normalize_token(req.name), req.version) for req in requirements}
    qt_major = _default_qt_major(option_graph)
    if not qt_major:
        return

    for item in _collect_resolved_cmake_find_packages(project_dir, qt_major):
        key = (_normalize_token(item["name"]), item.get("version"))
        if key in existing:
            continue
        providers = _provider_candidates(item["name"], ubuntu_version=ubuntu_version)
        if not providers:
            continue
        requirements.append(
            DependencyRequirement(
                id=f"dep:{_safe_id(item['name'])}",
                name=item["name"],
                ecosystem="cmake",
                version=item.get("version"),
                required=True,
                source=str(item.get("source") or "cmake"),
                evidence=str(item.get("evidence") or ""),
                confidence=0.75,
                providers=providers,
                conditions=list(item.get("conditions") or []),
                condition_status=_condition_status(list(item.get("conditions") or []), option_graph.get("options") or {}),
            )
        )
        existing.add(key)


def _add_find_program_requirements(
    requirements: list[DependencyRequirement],
    option_graph: dict[str, Any],
    *,
    ubuntu_version: str,
) -> None:
    existing = {_normalize_token(req.name) for req in requirements}
    for option_name, option in (option_graph.get("options") or {}).items():
        metadata = (option or {}).get("metadata") or {}
        program_names = metadata.get("program_names") or []
        evidence_items = metadata.get("evidence") or []
        if not program_names and not any("find_program" in str(item) for item in evidence_items):
            continue

        dep_name = _program_dependency_name(option_name, program_names)
        if not dep_name:
            continue
        key = _normalize_token(dep_name)
        if key in existing:
            continue
        conditions = list((option or {}).get("depends_on") or [])
        conditions.extend(f"NOT {name}" for name in (option or {}).get("negative_depends_on") or [])

        requirements.append(
            DependencyRequirement(
                id=f"dep:{_safe_id(dep_name)}",
                name=dep_name,
                ecosystem="program",
                required=True,
                source=str((option or {}).get("defined_in") or "cmake"),
                evidence="\n".join(str(item) for item in evidence_items) or f"find_program({option_name})",
                confidence=0.75,
                providers=_provider_candidates(dep_name, ubuntu_version=ubuntu_version),
                conditions=conditions,
                condition_status=_condition_status(conditions, option_graph.get("options") or {}),
            )
        )
        existing.add(key)


def _program_dependency_name(option_name: str, program_names: list[Any]) -> str | None:
    lowered_option = option_name.lower()
    if "lld" in lowered_option:
        return "ld.lld"
    if lowered_option.endswith("_llc_path") or lowered_option == "llc":
        return "llc"
    if lowered_option.endswith("_opt_path") or lowered_option == "opt":
        return "opt"

    for raw_name in program_names:
        name = str(raw_name).strip()
        if not name or "${" in name or "$<" in name:
            continue
        name = re.sub(r"-\d+(?:\.\d+)?$", "", name)
        if name:
            return name
    return None


def _infer_option_dependency_edges(
    option_graph: dict[str, Any],
    requirements: list[DependencyRequirement],
) -> list[dict[str, Any]]:
    options = option_graph.get("options") or {}
    edges = []
    for option_name, option in options.items():
        if _is_cmake_package_cache_option(option_name):
            continue
        option_hints = [option_name]
        description = str((option or {}).get("description") or "")
        option_hints.extend(re.findall(r"[A-Za-z][A-Za-z0-9_+-]{2,}", description))
        normalized_hints = {_normalize_token(item) for item in option_hints if item}
        if not normalized_hints:
            continue
        for req in requirements:
            haystack = _normalize_token(" ".join([req.name, req.evidence]))
            if any(hint and hint in haystack for hint in normalized_hints):
                edges.append(
                    {
                        "source": f"option:{option_name}",
                        "target": req.id,
                        "type": "requires_dependency",
                        "condition": option_name,
                        "defined_in": req.source,
                        "confidence": 0.45,
                        "metadata": {"inference": "option name/description appears in dependency evidence"},
                    }
                )
    return _dedupe_edges(edges)


def _provider_candidates(name: str, *, ubuntu_version: str) -> list[ProviderCandidate]:
    if _is_unresolved_dependency_name(name):
        return []
    key = _normalize_token(name)
    mapped = APT_PROVIDER_MAP.get(key)
    if mapped is None:
        mapped = next(
            (candidates for map_key, candidates in APT_PROVIDER_MAP.items() if _normalize_token(map_key) == key),
            [],
        )
    candidates = [ProviderCandidate(**asdict(candidate)) for candidate in mapped]
    for candidate in candidates:
        candidate.os_version = ubuntu_version
    if candidates:
        return candidates
    return [_fallback_provider(name, ubuntu_version=ubuntu_version)]


def _collect_cmake_requirement_conditions(project_dir: str) -> dict[str, list[str]]:
    conditions: dict[str, list[str]] = {}
    root = Path(project_dir)
    cmake_files = [path for path in root.rglob("*") if path.name == "CMakeLists.txt" or path.suffix == ".cmake"]
    for path in cmake_files:
        stack: list[str] = []
        for raw_line in path.read_text(errors="ignore").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if_match = re.match(r"if\s*\((.*?)\)\s*$", line, re.IGNORECASE)
            if if_match:
                stack.append(if_match.group(1).strip())
                continue
            elseif_match = re.match(r"elseif\s*\((.*?)\)\s*$", line, re.IGNORECASE)
            if elseif_match:
                if stack:
                    stack[-1] = elseif_match.group(1).strip()
                continue
            if re.match(r"else\s*\(?.*?\)?\s*$", line, re.IGNORECASE):
                if stack:
                    stack[-1] = _invert_condition(stack[-1])
                continue
            if re.match(r"endif\s*\(?.*?\)?\s*$", line, re.IGNORECASE):
                if stack:
                    stack.pop()
                continue

            for match in re.finditer(r"find_package\s*\(\s*([^\s\)]+)", line, re.IGNORECASE):
                dep_name = _normalize_dependency_name(match.group(1))
                if not dep_name or _is_unresolved_dependency_name(dep_name):
                    continue
                key = _normalize_token(dep_name)
                conditions.setdefault(key, [])
                for condition in stack:
                    if condition and condition not in conditions[key]:
                        conditions[key].append(condition)
    return conditions


def _collect_resolved_cmake_find_packages(project_dir: str, qt_major: str) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    root = Path(project_dir)
    cmake_files = [path for path in root.rglob("*") if path.name == "CMakeLists.txt" or path.suffix == ".cmake"]
    for path in cmake_files:
        stack: list[str] = []
        for raw_line in path.read_text(errors="ignore").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if_match = re.match(r"if\s*\((.*?)\)\s*$", line, re.IGNORECASE)
            if if_match:
                stack.append(if_match.group(1).strip())
                continue
            elseif_match = re.match(r"elseif\s*\((.*?)\)\s*$", line, re.IGNORECASE)
            if elseif_match:
                if stack:
                    stack[-1] = elseif_match.group(1).strip()
                continue
            if re.match(r"else\s*\(?.*?\)?\s*$", line, re.IGNORECASE):
                if stack:
                    stack[-1] = _invert_condition(stack[-1])
                continue
            if re.match(r"endif\s*\(?.*?\)?\s*$", line, re.IGNORECASE):
                if stack:
                    stack.pop()
                continue

            package_match = re.search(r"find_package\s*\((.*?)\)\s*$", line, re.IGNORECASE)
            if not package_match:
                continue
            args = package_match.group(1).split()
            if not args:
                continue
            package = _resolve_qt_package_token(args[0], qt_major)
            if not package:
                continue
            version = _literal_version(args[1:]) if len(args) > 1 else None
            source = str(path.relative_to(root))
            components = _find_package_components(args)
            if not (package.lower() in {f"qt{qt_major}".lower()} and components):
                resolved.append(
                    {
                        "name": _normalize_dependency_name(package),
                        "version": version,
                        "conditions": list(stack),
                        "source": source,
                        "evidence": line,
                    }
                )
            for component in components:
                resolved.append(
                    {
                        "name": _normalize_dependency_name(f"{package}{component}"),
                        "version": version,
                        "conditions": list(stack),
                        "source": source,
                        "evidence": line,
                    }
                )
    return resolved


def _resolve_qt_package_token(token: str, qt_major: str) -> str | None:
    replacements = {
        "${QT_DEFAULT_MAJOR_VERSION}": qt_major,
        "${copyq_qt}": f"Qt{qt_major}",
        "${COPYQ_QT}": f"Qt{qt_major}",
    }
    resolved = token
    for old, new in replacements.items():
        resolved = resolved.replace(old, new)
    if "$" in resolved or "{" in resolved or "}" in resolved:
        return None
    if resolved == f"Qt{qt_major}":
        return resolved
    if f"Qt{qt_major}" in resolved or f"qt{qt_major}" in resolved:
        return resolved
    return None


def _find_package_components(args: list[str]) -> list[str]:
    for index, arg in enumerate(args):
        if arg.upper() != "COMPONENTS":
            continue
        components = []
        for component in args[index + 1 :]:
            if component.upper() in {"OPTIONAL_COMPONENTS", "REQUIRED", "CONFIG", "NO_MODULE", "MODULE"}:
                break
            components.append(component)
        return components
    return []


def _literal_version(args: list[str]) -> str | None:
    if not args:
        return None
    candidate = args[0].strip("\"'")
    if re.match(r"^\d+(?:\.\d+)*$", candidate):
        return candidate
    return None


def _default_qt_major(option_graph: dict[str, Any]) -> str | None:
    option = (option_graph.get("options") or {}).get("WITH_QT6")
    if option is None:
        return None
    return "6" if _truthy_default(option.get("default")) else "5"


def _invert_condition(condition: str) -> str:
    condition = condition.strip()
    if re.match(r"^NOT\s+", condition, re.IGNORECASE):
        return re.sub(r"^NOT\s+", "", condition, flags=re.IGNORECASE).strip()
    return f"NOT ({condition})"


def _condition_status(conditions: list[str], options: dict[str, Any]) -> str:
    statuses = [_single_condition_status(condition, options) for condition in conditions]
    if "inactive_by_default" in statuses:
        return "inactive_by_default"
    if statuses and all(status == "active_by_default" for status in statuses):
        return "active_by_default"
    return "unknown"


def _single_condition_status(condition: str, options: dict[str, Any]) -> str:
    text = condition.strip()
    negated = False
    not_match = re.match(r"NOT\s*\(?\s*([A-Za-z][A-Za-z0-9_]*)\s*\)?$", text, re.IGNORECASE)
    plain_match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)$", text)
    if not_match:
        option_name = not_match.group(1)
        negated = True
    elif plain_match:
        option_name = plain_match.group(1)
    else:
        return "unknown"

    option = options.get(option_name)
    if not option:
        return "unknown"
    active = _truthy_default(option.get("default"))
    if negated:
        active = not active
    return "active_by_default" if active else "inactive_by_default"


def _truthy_default(value: Any) -> bool:
    return str(value).strip().strip("\"'").upper() in {"1", "ON", "YES", "TRUE", "Y"}


def _is_cmake_package_cache_option(option_name: str) -> bool:
    return option_name.endswith(("_DIR", "_FOUND", "_INCLUDE_DIR", "_INCLUDE_DIRS", "_LIBRARY", "_LIBRARIES"))


def _fallback_provider(name: str, *, ubuntu_version: str) -> ProviderCandidate:
    package_name = _guess_dev_package_name(name)
    confidence = 0.65 if package_name == name.strip().lower() else 0.25
    return ProviderCandidate(
        package_name,
        os_version=ubuntu_version,
        confidence=confidence,
        source="name-normalization-fallback",
        notes="Fallback candidate; validate against package index or docker build feedback.",
    )


def _guess_dev_package_name(name: str) -> str:
    raw = name.strip().lower()
    if raw.endswith(("-dev", "-dev-tools")):
        return raw
    token = _normalize_token(name).replace("_", "-")
    if token.startswith("lib") and token.endswith("-dev"):
        return token
    if token.startswith("lib"):
        return f"{token}-dev"
    return f"lib{token}-dev"


def _normalize_dependency_name(name: str) -> str:
    return re.sub(r"\s+", "", name.strip()).lower()


def _is_unresolved_dependency_name(name: str) -> bool:
    return "$" in name or "{" in name or "}" in name


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip("\"'")
    return text or None


def _confidence_score(value: Any) -> float:
    if str(value).lower() == "high":
        return 0.85
    if str(value).lower() == "medium":
        return 0.55
    if str(value).lower() == "low":
        return 0.3
    return 0.5


def _is_required_dependency(dep: dict[str, Any]) -> bool:
    evidence = str(dep.get("context") or "").lower()
    return "optional" not in evidence


def _provider_id(provider: dict[str, Any]) -> str:
    return f"provider:{provider.get('package_manager', 'apt')}:{_safe_id(str(provider.get('name') or 'unknown'))}"


def _dedupe_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    deduped = []
    for edge in edges:
        identity = (
            edge.get("source"),
            edge.get("target"),
            edge.get("type"),
            edge.get("condition", ""),
            edge.get("defined_in", ""),
        )
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(edge)
    return deduped


def _requirement_sort_key(req: DependencyRequirement) -> tuple[int, int, str]:
    provider_confidence = max((provider.confidence for provider in req.providers), default=0.0)
    if req.condition_status == "active_by_default":
        condition_priority = 0
    elif req.condition_status == "inactive_by_default":
        condition_priority = 2
    else:
        condition_priority = 1
    provider_priority = 0 if provider_confidence >= 0.7 else 1
    return condition_priority, provider_priority, req.name.lower()


def requirement_to_dict(req: DependencyRequirement) -> dict[str, Any]:
    return {
        "id": req.id,
        "name": req.name,
        "ecosystem": req.ecosystem,
        "version": req.version,
        "operator": req.operator,
        "required": req.required,
        "source": req.source,
        "evidence": req.evidence,
        "confidence": req.confidence,
        "conditions": req.conditions,
        "condition_status": req.condition_status,
        "providers": [asdict(provider) for provider in req.providers],
    }
