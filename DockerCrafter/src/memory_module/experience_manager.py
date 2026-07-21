from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any


MEMORY_FILE = Path("src/memory_module/experience.json")
MAX_CORE_MESSAGE_CHARS = 500
MAX_DIFF_CHARS = 12000


ERROR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Dependency Error: Package Not Found", re.compile(r"E: Unable to locate package\s+([A-Za-z0-9._+:-]+)")),
    ("Environment Error: Command Not Found", re.compile(r"(?:/bin/sh:\s+\d+:\s+)?([A-Za-z0-9._+:-]+): command not found|([A-Za-z0-9._+:-]+): not found")),
    ("CMake Error: Package Not Found", re.compile(r"Could (?:NOT|not) find (?:a package configuration file provided by\s+)?[\"']?([A-Za-z0-9._+:-]+)[\"']?", re.IGNORECASE)),
    ("CMake Error: Missing Config", re.compile(r"Find([A-Za-z0-9_+:-]+)\.cmake|([A-Za-z0-9_+:-]+)Config\.cmake")),
    ("Compiler Error: Header Not Found", re.compile(r"fatal error: [\"<']?([^\"'>:\s]+)[\"'>]?: No such file or directory")),
    ("Linker Error: Undefined Reference", re.compile(r"undefined reference to [`']([^`']+)['`]")),
    ("Linker Error: Library Not Found", re.compile(r"(?:ld|lld): cannot find -l([A-Za-z0-9_+.-]+)")),
    ("Network Error: Download Failed", re.compile(r"(SSL connect error|Connection reset by peer|Failed to connect|Could not resolve host|download.*failed)", re.IGNORECASE)),
    ("System Error: Out Of Memory", re.compile(r"(?:g\+\+|clang\+\+|cc1plus).*fatal error: Killed|signal: killed", re.IGNORECASE)),
    ("Test Error: Failing Test", re.compile(r"(\d+)% tests passed,\s+\d+ tests failed|FAILED|Failures", re.IGNORECASE)),
]


def _truncate(text: Any, limit: int) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False, sort_keys=True)
        except TypeError:
            text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _normalize_core_message(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(
            marker in stripped.lower()
            for marker in (
                "error",
                "failed",
                "could not",
                "could not find",
                "fatal",
                "undefined reference",
                "not found",
                "unable to locate",
                "connection reset",
                "ssl connect",
            )
        ):
            lines.append(stripped)
        if len(lines) >= 8:
            break
    if not lines:
        lines = [line.strip() for line in text.splitlines() if line.strip()][-8:]
    return _truncate("\n".join(lines), MAX_CORE_MESSAGE_CHARS)


def create_problem_fingerprint(
    error_text: str,
    *,
    project_name: str | None = None,
    build_system_name: str | None = None,
    dockerfile: str | None = None,
) -> dict[str, Any]:
    error_text = error_text or ""
    error_type = "Generic Build/Verification Error"
    match_text = ""
    for candidate_type, pattern in ERROR_PATTERNS:
        match = pattern.search(error_text)
        if not match:
            continue
        error_type = candidate_type
        match_text = next((group for group in match.groups() if group), match.group(0))
        break

    core_message = _normalize_core_message(error_text)
    environment_context = {
        "project_name": project_name,
        "build_system_name": build_system_name,
    }
    if dockerfile:
        base_match = re.search(r"^\s*FROM\s+([^\s]+)", dockerfile, re.IGNORECASE | re.MULTILINE)
        if base_match:
            environment_context["base_image"] = base_match.group(1)

    identity = {
        "type": error_type,
        "match": match_text,
        "core_message": core_message,
        "project_name": project_name,
        "build_system_name": build_system_name,
    }
    fingerprint_id = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "fingerprint_id": fingerprint_id,
        "error_type": error_type,
        "details": {
            "match": match_text,
            "core_message": core_message,
        },
        "environment_context": {key: value for key, value in environment_context.items() if value},
    }


def _load_memory(memory_file: Path = MEMORY_FILE) -> list[dict[str, Any]]:
    if not memory_file.exists():
        return []
    try:
        data = json.loads(memory_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _write_memory(experiences: list[dict[str, Any]], memory_file: Path = MEMORY_FILE) -> None:
    memory_file.parent.mkdir(parents=True, exist_ok=True)
    memory_file.write_text(json.dumps(experiences, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def add_experience(
    problem_fingerprint: dict[str, Any],
    solution: dict[str, Any],
    *,
    memory_type: str,
    provenance: dict[str, Any] | None = None,
    memory_file: Path = MEMORY_FILE,
) -> dict[str, Any]:
    experiences = _load_memory(memory_file)
    fingerprint_id = problem_fingerprint.get("fingerprint_id")
    existing = next(
        (
            item
            for item in experiences
            if (item.get("problem_fingerprint") or {}).get("fingerprint_id") == fingerprint_id
            and item.get("type") == memory_type
        ),
        None,
    )

    if existing is None:
        existing = {
            "type": memory_type,
            "problem_fingerprint": problem_fingerprint,
            "solutions": [],
            "confidence_score": 1.0,
            "provenance": [],
        }
        experiences.append(existing)
    else:
        existing["confidence_score"] = round(float(existing.get("confidence_score", 1.0)) + 0.1, 3)

    solutions = existing.setdefault("solutions", [])
    solution_key = json.dumps(
        {
            "summary": solution.get("summary"),
            "command": solution.get("command"),
            "commands": solution.get("commands"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    duplicate = any(
        json.dumps(
            {
                "summary": item.get("summary"),
                "command": item.get("command"),
                "commands": item.get("commands"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        == solution_key
        for item in solutions
        if isinstance(item, dict)
    )
    if not duplicate:
        solutions.append(solution)

    if provenance:
        existing.setdefault("provenance", []).append(provenance)

    _write_memory(experiences, memory_file)
    return existing


def _dockerfile_diff(before: str, after: str) -> str:
    diff = "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="before/Dockerfile",
            tofile="after/Dockerfile",
            lineterm="",
        )
    )
    return _truncate(diff, MAX_DIFF_CHARS)


def _build_solution_from_history(history_dir: Path, success_round: int, current_dockerfile: Path) -> dict[str, Any]:
    before = _read_text(history_dir / f"Dockerfile-v{success_round}")
    after = _read_text(history_dir / f"Dockerfile-v{success_round + 1}") or _read_text(current_dockerfile)
    diff = _dockerfile_diff(before, after) if before and after else ""
    return {
        "summary": "Dockerfile build failure was resolved by the following Dockerfile change.",
        "command": diff or _truncate(after, MAX_DIFF_CHARS),
        "artifact_kind": "dockerfile_diff" if diff else "dockerfile",
    }


def _first_failed_build_context(build_phase: dict[str, Any]) -> tuple[str, int | None]:
    details = build_phase.get("details") or {}
    rounds = details.get("fix_rounds") or []
    for item in rounds:
        if item.get("type") == "dockerfile_fix" and item.get("status") == "success":
            trigger_error = item.get("trigger_error") or ""
            round_index = item.get("round")
            return str(trigger_error), int(round_index) if isinstance(round_index, int) else None
    attempts = details.get("attempts") or []
    for attempt in attempts:
        if not attempt.get("success"):
            return str(attempt.get("failure_context") or attempt.get("error_message") or attempt.get("message") or ""), None
    return "", None


def _extract_debug_commands(rounds: list[dict[str, Any]]) -> list[str]:
    for item in rounds:
        result = item.get("result") or {}
        commands = result.get("commands") or []
        if isinstance(commands, list):
            return [str(command) for command in commands if command]
    return []


def learn_from_pipeline_result(
    result: Any,
    *,
    artifact_dir: str | Path,
    history_dir: str | Path | None,
    dockerfile_path: str | Path,
    project_name: str,
    build_system_name: str | None,
) -> list[dict[str, Any]]:
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    if not (payload.get("success") and payload.get("final_status") == "success"):
        return []

    artifact_dir = Path(artifact_dir)
    history_path = Path(history_dir) if history_dir else None
    dockerfile = _read_text(Path(dockerfile_path))
    phases = payload.get("phases") or []
    learned: list[dict[str, Any]] = []

    build_phase = next((phase for phase in phases if phase.get("name") == "build_base_image"), None)
    if build_phase and history_path and history_path.exists():
        error_text, success_round = _first_failed_build_context(build_phase)
        if error_text and success_round is not None:
            fingerprint = create_problem_fingerprint(
                error_text,
                project_name=project_name,
                build_system_name=build_system_name,
                dockerfile=dockerfile,
            )
            solution = _build_solution_from_history(history_path, success_round, Path(dockerfile_path))
            learned.append(
                add_experience(
                    fingerprint,
                    solution,
                    memory_type="build",
                    provenance={
                        "artifact_name": payload.get("artifact_name"),
                        "instance_id": payload.get("instance_id"),
                        "history_dir": str(history_path),
                        "success_round": success_round,
                        "pipeline_result": payload.get("output_path"),
                    },
                )
            )

    debug_phase = next((phase for phase in phases if phase.get("name") == "verification_debugger" and phase.get("success")), None)
    if debug_phase:
        details = debug_phase.get("details") or {}
        rounds = details.get("rounds") or []
        initial_failure = ""
        for phase in phases:
            if phase.get("name") == "verify_reproduction" and not phase.get("success"):
                initial_failure = json.dumps(phase.get("details") or {}, ensure_ascii=False, sort_keys=True)
                break
        if not initial_failure:
            initial_failure = json.dumps(rounds[0].get("result") if rounds else details, ensure_ascii=False, sort_keys=True)
        commands = _extract_debug_commands(rounds)
        if initial_failure and commands:
            fingerprint = create_problem_fingerprint(
                initial_failure,
                project_name=project_name,
                build_system_name=build_system_name,
                dockerfile=dockerfile,
            )
            solution = {
                "summary": "Verification failure was recovered by in-container debugging commands.",
                "command": "\n".join(commands[-20:]),
                "commands": commands,
                "artifact_kind": "debug_trajectory",
            }
            learned.append(
                add_experience(
                    fingerprint,
                    solution,
                    memory_type="debug",
                    provenance={
                        "artifact_name": payload.get("artifact_name"),
                        "instance_id": payload.get("instance_id"),
                        "debug_trajectory": str(artifact_dir / "debug_trajectory.json"),
                        "pipeline_result": payload.get("output_path"),
                    },
                )
            )

    if learned:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "memory_extracted.json").write_text(
            json.dumps(learned, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return learned
