from __future__ import annotations

from typing import Any, TypedDict

try:
    from typing import NotRequired  # Python 3.11+
except ImportError:
    from typing_extensions import NotRequired


class PbtAgentState(TypedDict):
    """LangGraph state: load_context → single_pbt_agent → differential_evaluator → finalize."""

    # -----------------------------------------------------------------
    # Required
    # -----------------------------------------------------------------
    instance: dict[str, Any]

    # -----------------------------------------------------------------
    # Context / environment
    # -----------------------------------------------------------------
    project_root: NotRequired[str]
    output_dir: NotRequired[str]
    docker_image: NotRequired[str]
    container_repo: NotRequired[str]
    patch_dir: NotRequired[str]

    # -----------------------------------------------------------------
    # Generation plan (replaces pbt_properties)
    # Schema v2; validated by properties.validate_generation_plan()
    # -----------------------------------------------------------------
    generation_plan: NotRequired[dict[str, Any] | None]
    generation_plan_path: NotRequired[str | None]

    # -----------------------------------------------------------------
    # Agent control
    # -----------------------------------------------------------------
    use_docker: NotRequired[bool]
    skip_single_agent_llm: NotRequired[bool]
    max_iterations: NotRequired[int]
    pbt_repair_rounds: NotRequired[int]
    pbt_repair_round: NotRequired[int]
    pbt_repair_feedback: NotRequired[str | None]
    pbt_tool_context: NotRequired[Any]

    # -----------------------------------------------------------------
    # Agent outputs (golden track artifacts)
    # harness_patch: unified diff of harness code added on top of golden_patch
    # corpus_path: host-side path to corpus.jsonl extracted from golden container
    # -----------------------------------------------------------------
    harness_patch: NotRequired[str]
    build_sh: NotRequired[str]
    corpus_path: NotRequired[str | None]

    # -----------------------------------------------------------------
    # Attempt / trajectory logging
    # -----------------------------------------------------------------
    attempt_logs: NotRequired[list[dict[str, Any]]]
    trajectory: NotRequired[list[dict[str, Any]]]
    execution_summary: NotRequired[dict[str, Any] | None]

    # -----------------------------------------------------------------
    # Feasibility (set by single_pbt_agent)
    # -----------------------------------------------------------------
    feasible: NotRequired[bool | None]
    failure_stage: NotRequired[str | None]
    failure_reason: NotRequired[str | None]

    # -----------------------------------------------------------------
    # Differential evaluation results
    # -----------------------------------------------------------------
    golden_track_result: NotRequired[dict[str, Any] | None]
    candidate_track_result: NotRequired[dict[str, Any] | None]   # deprecated: use candidate_track_results
    differential_verdict: NotRequired[dict[str, Any] | None]     # deprecated: use per_patch_verdicts

    # Multi-candidate differential results (keyed by patch name, e.g. "qwen3", "gpt5")
    candidate_track_results: NotRequired[dict[str, dict[str, Any]] | None]
    per_patch_verdicts: NotRequired[dict[str, dict[str, Any]] | None]

    # -----------------------------------------------------------------
    # Final result (assembled by finalize node)
    # -----------------------------------------------------------------
    result: NotRequired[dict[str, Any] | None]
