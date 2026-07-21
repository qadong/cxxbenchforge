"""
LangGraph pipeline: load_context → single_pbt_agent → differential_evaluator → finalize.

Execution model (breaking change from v1):
  - single_pbt_agent: LLM builds harness on golden track (iterative validation)
  - differential_evaluator: runs golden track one-shot + candidate track one-shot,
    compares case-level results via shared corpus
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, StateGraph

from .budget import load_budget_from_env
from .case_compare import differential_compare
from .corpus_models import load_case_results, load_corpus
from .deps_bootstrap import initial_build_sh_header
from .properties import (
    extract_generation_plan_from_instance,
    load_generation_plan_from_path,
    validate_generation_plan,
)
from .single_agent_runner import prepare_tool_context, run_programmatic_pbt_validation, run_single_pbt_react_agent
from .state import PbtAgentState
from .track_runner import run_candidate_track, run_golden_track


# ---------------------------------------------------------------------------
# Candidate patch resolution
# ---------------------------------------------------------------------------

def _is_valid_patch(content: Any) -> bool:
    if not isinstance(content, str):
        return False
    s = content.strip()
    return bool(s) and (s.startswith("diff") or s.startswith("--- "))


def _resolve_candidate_patches(instance: dict[str, Any], project_root: str) -> list[tuple[str, str]]:
    """
    Return list of (patch_name, patch_content) for all valid candidate patches.

    Priority rules:
      - "qwen3" patch: included when qwen3_repair_success is True and qwen3_patch is valid
      - "gpt5"  patch: included when gpt5_repair_success is True and gpt5_patch is valid
      - Fallback (legacy): candidate_patch / candidate_patch_path / gpt5_patch_path
        used as "candidate" when none of the above success-gated fields are present
    """
    results: list[tuple[str, str]] = []

    grouped_candidates = instance.get("candidate_patches")
    if isinstance(grouped_candidates, list):
        for i, item in enumerate(grouped_candidates, start=1):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("id") or f"candidate_{i}")
            content = item.get("patch")
            patch_path = item.get("patch_path") or item.get("candidate_patch_path")
            if not _is_valid_patch(content) and patch_path:
                p = str(patch_path).strip()
                for candidate in (p, os.path.normpath(os.path.join(project_root, p))):
                    if os.path.isabs(candidate) and os.path.isfile(candidate):
                        content = Path(candidate).read_text(encoding="utf-8", errors="replace")
                        break
            if _is_valid_patch(content):
                results.append((name, content))
        if results:
            return results

    model_gates = [
        ("qwen3", "qwen3_repair_success", "qwen3_patch"),
        ("gpt5",  "gpt5_repair_success",  "gpt5_patch"),
    ]
    found_any_gated = False
    for name, success_key, patch_key in model_gates:
        if instance.get(success_key) is True:
            content = instance.get(patch_key)
            if _is_valid_patch(content):
                results.append((name, content))
                found_any_gated = True

    if found_any_gated:
        return results

    # Fallback: legacy single-patch resolution
    for key in ("candidate_patch_path", "gpt5_patch_path"):
        p = instance.get(key)
        if p and str(p).strip():
            p = str(p).strip()
            for candidate in (p, os.path.normpath(os.path.join(project_root, p))):
                if os.path.isabs(candidate) and os.path.isfile(candidate):
                    return [("candidate", Path(candidate).read_text(encoding="utf-8"))]
    for key in ("gpt5_patch", "candidate_patch"):
        content = instance.get(key)
        if _is_valid_patch(content):
            return [("candidate", content)]

    return []


# ---------------------------------------------------------------------------
# load_context
# ---------------------------------------------------------------------------

def _node_load_context(state: PbtAgentState) -> PbtAgentState:
    instance = state["instance"]
    path = state.get("generation_plan_path")
    preloaded = state.get("generation_plan")
    doc: dict[str, Any] | None = preloaded if isinstance(preloaded, dict) else None

    if doc is not None:
        pass
    elif path and os.path.isfile(path):
        try:
            doc = load_generation_plan_from_path(path)
        except (OSError, ValueError) as e:
            return {
                **state,
                "generation_plan": None,
                "failure_stage": "load_path",
                "result": {"status": "error", "reason": str(e)},
            }
    else:
        doc = extract_generation_plan_from_instance(instance)

    if doc is not None:
        errs = validate_generation_plan(doc)
        if errs:
            return {
                **state,
                "generation_plan": None,
                "failure_stage": "invalid_plan",
                "result": {"status": "error", "reason": errs},
            }

    return {**state, "generation_plan": doc, "failure_stage": None}


# ---------------------------------------------------------------------------
# single_pbt_agent
# ---------------------------------------------------------------------------

def _node_single_pbt_agent(state: PbtAgentState) -> PbtAgentState:
    if state.get("failure_stage") in ("load_path", "invalid_plan"):
        return state

    inst = state["instance"]
    pr = state.get("project_root") or "."
    docker_image = (state.get("docker_image") or "").strip()
    container_repo = (state.get("container_repo") or "/home/project").strip()

    ctx = state.get("pbt_tool_context")
    if ctx is None:
        ctx = prepare_tool_context(
            inst,
            pr,
            docker_image=docker_image,
            container_repo=container_repo,
            output_dir=state.get("output_dir"),
        )

    if state.get("generation_plan"):
        ctx.session.generation_plan = state["generation_plan"]

    if state.get("skip_single_agent_llm"):
        if (inst.get("harness_patch") or "").strip():
            ctx.session.harness_patch = inst["harness_patch"]
        run_programmatic_pbt_validation(ctx)
    else:
        run_single_pbt_react_agent(ctx, feedback=state.get("pbt_repair_feedback"))
        if ctx.session.generation_plan is None and state.get("generation_plan"):
            ctx.session.generation_plan = state["generation_plan"]

    return {
        **state,
        "generation_plan": ctx.session.generation_plan or state.get("generation_plan"),
        "harness_patch": ctx.session.harness_patch,
        "build_sh": ctx.session.build_sh,
        "attempt_logs": ctx.session.attempt_logs,
        "trajectory": ctx.session.trajectory,
        "execution_summary": ctx.session.execution_summary,
        "feasible": ctx.session.feasible,
        "failure_stage": ctx.session.failure_stage,
        "failure_reason": ctx.session.failure_reason,
        "patch_dir": str(ctx.patch_dir),
        "pbt_tool_context": ctx,
        "pbt_repair_feedback": None,
    }


# ---------------------------------------------------------------------------
# differential_evaluator
# ---------------------------------------------------------------------------

def _node_differential_evaluator(state: PbtAgentState) -> PbtAgentState:
    if state.get("failure_stage") in ("load_path", "invalid_plan"):
        return {
            **state,
            "differential_verdict": {"verdict": "skipped", "reason": "load_context_failed"},
        }

    inst = state["instance"]
    pr = state.get("project_root") or "."
    budget = load_budget_from_env()

    docker_image = (state.get("docker_image") or "").strip()
    container_repo = (state.get("container_repo") or "").strip()

    if not docker_image or not container_repo:
        return {
            **state,
            "differential_verdict": {
                "verdict": "skipped",
                "reason": "no_docker_image_or_container_repo",
            },
        }

    def _ensure_trailing_newline(s: str) -> str:
        s = s or ""
        return s if s.endswith("\n") else s + "\n" if s else s

    golden_patch = _ensure_trailing_newline(inst.get("golden_patch") or "")
    harness_patch = _ensure_trailing_newline(state.get("harness_patch") or "")

    candidate_patches = _resolve_candidate_patches(inst, pr)
    if not candidate_patches:
        return {
            **state,
            "differential_verdict": {"verdict": "skipped", "reason": "no_candidate_patch"},
            "per_patch_verdicts": {},
        }

    if not harness_patch:
        return {
            **state,
            "differential_verdict": {"verdict": "skipped", "reason": "no_harness_patch"},
            "per_patch_verdicts": {},
        }

    plan = state.get("generation_plan") or {}
    replay_spec = plan.get("replay_spec") or {}
    build_cmd = replay_spec.get("build_cmd", "")
    corpus_gen_cmd = replay_spec.get("corpus_cmd", "")
    replay_cmd = replay_spec.get("replay_cmd", "")
    pre_install_cmd = replay_spec.get("pre_install_cmd", "")

    work_dir = Path(tempfile.mkdtemp(prefix="brata_diff_eval_"))
    timeout = budget.max_differential_time

    # --- Golden track (run once, shared by all candidate patches) ---
    golden_result = run_golden_track(
        image=docker_image,
        container_repo=container_repo,
        golden_patch=golden_patch,
        harness_patch=harness_patch,
        build_cmd=build_cmd,
        corpus_gen_cmd=corpus_gen_cmd,
        replay_cmd=replay_cmd,
        pre_install_cmd=pre_install_cmd,
        work_dir=work_dir,
        timeout=timeout,
    )

    if not golden_result.success:
        err_verdict = {
            "verdict": "error",
            "reason": f"golden_track_failed at {golden_result.failure_stage}: {golden_result.failure_reason}",
        }
        return {
            **state,
            "golden_track_result": golden_result.to_dict(),
            "differential_verdict": err_verdict,
            "per_patch_verdicts": {name: err_verdict for name, _ in candidate_patches},
            "candidate_track_results": {},
        }

    corpus_host_path = golden_result.corpus_path
    corpus = load_corpus(corpus_host_path) if corpus_host_path else []

    # --- Candidate tracks (one per patch) ---
    per_patch_verdicts: dict[str, dict] = {}
    candidate_track_results: dict[str, dict] = {}

    for patch_name, patch_content in candidate_patches:
        cand_work = work_dir / patch_name
        cand_work.mkdir(parents=True, exist_ok=True)

        candidate_result = run_candidate_track(
            image=docker_image,
            container_repo=container_repo,
            candidate_patch=_ensure_trailing_newline(patch_content),
            harness_patch=harness_patch,
            build_cmd=build_cmd,
            replay_cmd=replay_cmd,
            corpus_host_path=corpus_host_path,
            pre_install_cmd=pre_install_cmd,
            work_dir=cand_work,
            timeout=timeout,
        )

        verdict = differential_compare(
            golden_results=golden_result.case_results,
            candidate_results=candidate_result.case_results,
            corpus=corpus,
        )

        candidate_track_results[patch_name] = candidate_result.to_dict()
        per_patch_verdicts[patch_name] = verdict.to_dict()

    # Summary verdict: "pass" if all non-error patches pass, "fail" if any fails,
    # "error" if all are errors.
    non_error = {n: v for n, v in per_patch_verdicts.items() if v.get("verdict") not in ("error", "skipped")}
    if not non_error:
        summary_verdict = {
            "verdict": "error",
            "reason": "all candidate tracks failed",
            "per_patch": per_patch_verdicts,
        }
    elif all(v.get("verdict") == "pass" for v in non_error.values()):
        summary_verdict = {"verdict": "pass", "per_patch": per_patch_verdicts}
    else:
        summary_verdict = {"verdict": "fail", "per_patch": per_patch_verdicts}

    # Keep backward-compat single fields from the first candidate
    first_name = candidate_patches[0][0]
    first_result = candidate_track_results.get(first_name)

    return {
        **state,
        "golden_track_result": golden_result.to_dict(),
        "candidate_track_result": first_result,           # legacy single field
        "candidate_track_results": candidate_track_results,
        "corpus_path": str(corpus_host_path) if corpus_host_path else None,
        "differential_verdict": summary_verdict,          # legacy summary
        "per_patch_verdicts": per_patch_verdicts,
    }


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------

def _node_finalize(state: PbtAgentState) -> PbtAgentState:
    instance_id = state["instance"].get("instance_id", "unknown")
    verdict = state.get("differential_verdict") or {"verdict": "skipped", "reason": "early_pipeline_stop"}
    feas = state.get("feasible")

    load_failed = state.get("failure_stage") in ("load_path", "invalid_plan")
    v = verdict.get("verdict", "skipped")

    if load_failed:
        st = "failure"
    elif feas is not True:
        st = "failure"
    elif v == "pass":
        st = "success"
    else:
        st = "failure"

    out: dict[str, Any] = {
        "status": st,
        "instance_id": instance_id,
        "generation_plan": state.get("generation_plan"),
        "harness_patch": state.get("harness_patch") or "",
        "build_sh": state.get("build_sh") or initial_build_sh_header(),
        "execution_summary": state.get("execution_summary") or {},
        "attempt_logs": state.get("attempt_logs") or [],
        "golden_track_result": state.get("golden_track_result"),
        "candidate_track_result": state.get("candidate_track_result"),
        "candidate_track_results": state.get("candidate_track_results") or {},
        "corpus_path": state.get("corpus_path"),
        "differential_verdict": verdict,
        "per_patch_verdicts": state.get("per_patch_verdicts") or {},
        "feasible": feas,
        "failure_stage": state.get("failure_stage"),
        "failure_reason": state.get("failure_reason"),
        "pbt_repair_round": state.get("pbt_repair_round", 0),
        "pbt_repair_rounds": state.get("pbt_repair_rounds", 0),
    }
    return {**state, "result": out}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _route_after_load(state: PbtAgentState) -> Literal["single_pbt_agent", "finalize"]:
    if state.get("failure_stage") in ("load_path", "invalid_plan"):
        return "finalize"
    return "single_pbt_agent"


def _needs_repair(state: PbtAgentState) -> bool:
    max_rounds = int(state.get("pbt_repair_rounds") or 0)
    current = int(state.get("pbt_repair_round") or 0)
    if current >= max_rounds:
        return False
    if state.get("skip_single_agent_llm"):
        return False
    verdict = state.get("differential_verdict") or {}
    v = verdict.get("verdict")
    per_patch = verdict.get("per_patch") or state.get("per_patch_verdicts") or {}
    if any(isinstance(pv, dict) and pv.get("verdict") in {"vacuous", "error", "skipped"} for pv in per_patch.values()):
        return True
    golden = state.get("golden_track_result")
    if isinstance(golden, dict) and golden.get("success") is False:
        return True
    # In strengthening, summary "fail" only means useful kill if at least one
    # per-patch verdict has a real mismatch/missing-case signal.
    return v in {"pass", "error", "skipped", "vacuous"} or state.get("feasible") is not True


def _format_repair_feedback(state: PbtAgentState) -> str:
    verdict = state.get("differential_verdict") or {}
    per_patch = verdict.get("per_patch") or state.get("per_patch_verdicts") or {}
    golden = state.get("golden_track_result")
    candidate = state.get("candidate_track_results") or {}
    failure = state.get("failure_reason") or ""

    golden_failed = isinstance(golden, dict) and golden.get("success") is False
    vacuous_patch_ids = [
        name for name, pv in per_patch.items()
        if isinstance(pv, dict) and pv.get("verdict") == "vacuous"
    ]
    survived_patch_ids = [
        name for name, pv in per_patch.items()
        if isinstance(pv, dict) and pv.get("verdict") == "pass"
    ]
    error_patch_ids = [
        name for name, pv in per_patch.items()
        if isinstance(pv, dict) and pv.get("verdict") in {"error", "skipped"}
    ]

    repair_priority = []
    if golden_failed:
        repair_priority.append(
            "GOLDEN_FAILED: The current harness/oracle is invalid because golden replay failed. "
            "First repair corpus/oracle/replay so golden passes all generated cases. Do not add or keep "
            "expected outputs unless they are verified against golden behavior."
        )
    if vacuous_patch_ids:
        repair_priority.append(
            "VACUOUS_PATCHES: " + ", ".join(vacuous_patch_ids) + ". This is not a kill. "
            "Both tracks failed or no comparable semantic signal was produced. Preserve/restore golden-pass behavior "
            "before trying to distinguish candidates."
        )
    if survived_patch_ids:
        repair_priority.append(
            "SURVIVED_PATCHES: " + ", ".join(survived_patch_ids) + ". Golden passed and candidate matched. "
            "Strengthen cases/oracle to expose an observable semantic difference while keeping golden pass."
        )
    if error_patch_ids:
        repair_priority.append(
            "ERROR_OR_SKIPPED_PATCHES: " + ", ".join(error_patch_ids) + ". Treat as invalid harness/evaluation until "
            "the candidate replay produces comparable case_results."
        )
    if not repair_priority:
        repair_priority.append("No specific per-patch repair class detected; inspect the track results and keep golden pass as the first invariant.")

    def _compact(obj: Any, limit: int = 6000) -> str:
        text = json.dumps(obj, ensure_ascii=False, default=str)
        return text if len(text) <= limit else text[:limit] + f"... [truncated {len(text)} chars]"

    return (
        "=== BRATA internal repair feedback ===\n"
        "Continue from the previous harness, generation_plan, build/debug context, and files already inspected. "
        "Do not restart broad repository exploration. Only inspect additional files needed for this concrete failure.\n\n"
        f"repair_round: {int(state.get('pbt_repair_round') or 0) + 1}\n"
        f"summary_verdict: {verdict.get('verdict')}\n"
        f"summary_reason: {verdict.get('reason') or ''}\n"
        f"feasible: {state.get('feasible')}\n"
        f"failure_stage: {state.get('failure_stage') or ''}\n"
        f"failure_reason: {str(failure)[-2000:]}\n"
        f"repair_priority:\n- " + "\n- ".join(repair_priority) + "\n"
        f"per_patch_verdicts: {_compact(per_patch, 6000)}\n"
        f"golden_track_result: {_compact(golden, 4000)}\n"
        f"candidate_track_results: {_compact(candidate, 6000)}\n\n"
        "Repair rule order:\n"
        "1. If golden failed, fix the harness/corpus/oracle until golden replay passes all cases. Candidate failure is useless before this.\n"
        "2. If verdict is vacuous, treat the augmentation as failed, not killed; restore comparable case_results on both tracks.\n"
        "3. Only after golden passes should you strengthen the oracle/cases to make the target candidate fail with mismatch or missing-case evidence.\n"
        "4. Do not invent internal API contracts. If direct helper calls make golden fail, use the real public call path or adjust expected outputs to verified golden behavior.\n\n"
        "Revise the existing BRATA harness so golden still passes and the target survived candidate fails. "
        "Prefer editing the previous harness or generation_plan over creating a new approach from scratch. "
        "After editing, rerun apply_patch, build, generate_corpus, and replay before calling finish_pbt_agent.\n"
    )


def _node_prepare_repair(state: PbtAgentState) -> PbtAgentState:
    return {
        **state,
        "pbt_repair_round": int(state.get("pbt_repair_round") or 0) + 1,
        "pbt_repair_feedback": _format_repair_feedback(state),
        "failure_stage": None,
        "failure_reason": None,
    }


def _route_after_differential(state: PbtAgentState) -> Literal["prepare_repair", "finalize"]:
    return "prepare_repair" if _needs_repair(state) else "finalize"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_pbt_graph():
    g = StateGraph(PbtAgentState)
    g.add_node("load_context", _node_load_context)
    g.add_node("single_pbt_agent", _node_single_pbt_agent)
    g.add_node("differential_evaluator", _node_differential_evaluator)
    g.add_node("prepare_repair", _node_prepare_repair)
    g.add_node("finalize", _node_finalize)

    g.set_entry_point("load_context")
    g.add_conditional_edges(
        "load_context",
        _route_after_load,
        {"single_pbt_agent": "single_pbt_agent", "finalize": "finalize"},
    )
    g.add_edge("single_pbt_agent", "differential_evaluator")
    g.add_conditional_edges(
        "differential_evaluator",
        _route_after_differential,
        {"prepare_repair": "prepare_repair", "finalize": "finalize"},
    )
    g.add_edge("prepare_repair", "single_pbt_agent")
    g.add_edge("finalize", END)
    return g.compile()


def invoke_pbt_graph(initial: PbtAgentState) -> PbtAgentState:
    """Execute graph and return full state. Trajectory is in 'trajectory' field."""
    app = build_pbt_graph()
    return app.invoke(initial)


def run_pbt_graph(initial: PbtAgentState) -> dict[str, Any]:
    """Return only the finalize 'result' dict (without trajectory)."""
    return invoke_pbt_graph(initial).get("result") or {}
