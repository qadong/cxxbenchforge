"""Shared mutable context for PBT tools and single_pbt_agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PbtSession:
    """Per-run session state closed over by tools (golden track only)."""

    generation_plan: dict[str, Any] | None = None

    # harness code: repo-relative path → content (golden-applied baseline)
    baseline_files: dict[str, str] = field(default_factory=dict)
    working_files: dict[str, str] = field(default_factory=dict)

    # Synthesized harness patch (baseline → working_files diff)
    harness_patch: str = ""

    # Bootstrapping shell additions (deps, env, cmake wiring)
    build_sh: str = ""

    # Logging
    attempt_logs: list[dict[str, Any]] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    message_history: list[Any] = field(default_factory=list)

    # Last container run result (updated by run_in_container tool)
    last_run_result: dict[str, Any] | None = None

    # True iff the most recent replay stage exited 0
    last_replay_ok: bool = False

    # True iff corpus generation succeeded (generate_corpus stage exited 0)
    last_corpus_ok: bool = False

    # Structured diagnostics for finalize
    execution_summary: dict[str, Any] = field(default_factory=dict)

    # Termination state
    finished: bool = False
    feasible: bool | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None

    def log_attempt(self, kind: str, payload: dict[str, Any]) -> None:
        self.attempt_logs.append({"kind": kind, **payload})


@dataclass
class PbtToolContext:
    instance: dict[str, Any]
    project_root: str
    output_dir: Path | None
    patch_dir: Path
    docker_image: str
    container_repo: str
    build_cmd: str
    corpus_gen_cmd: str
    replay_cmd: str
    budget: Any  # PbtBudget
    session: PbtSession = field(default_factory=PbtSession)
