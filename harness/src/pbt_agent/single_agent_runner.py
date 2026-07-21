"""ReAct single_pbt_agent: create_react_agent + PBT tools; optional programmatic validation."""
from __future__ import annotations

import json
import logging
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from .budget import load_budget_from_env
from .context import PbtSession, PbtToolContext
from .docker_stages import run_docker_stage
from .llm_client import get_pbt_llm
from .prompts import SINGLE_PBT_SYSTEM, SINGLE_PBT_TASK_USER
from .token_usage import extract_token_usage, sum_message_token_usage
from .tools import make_pbt_tools

_LOG_REACT = logging.getLogger("pbt_agent.react")
_LOG_PROG = logging.getLogger("pbt_agent.programmatic")

_MAX_TRACE_FIELD_CHARS = 400_000


def _truncate_trace_str(s: str, *, max_len: int = _MAX_TRACE_FIELD_CHARS) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"\n... [truncated, original_len={len(s)}]"


def _truncate_nested(v: Any, *, depth: int = 0) -> Any:
    if depth > 16:
        return "<max_depth>"
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        return _truncate_trace_str(v)
    if isinstance(v, dict):
        return {str(k): _truncate_nested(vv, depth=depth + 1) for k, vv in v.items()}
    if isinstance(v, (list, tuple)):
        return [_truncate_nested(vv, depth=depth + 1) for vv in v]
    return _truncate_trace_str(str(v))


def _content_to_trace_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return _truncate_trace_str(content)
    try:
        return _truncate_trace_str(json.dumps(content, ensure_ascii=False))
    except (TypeError, ValueError):
        return _truncate_trace_str(str(content))


def _tool_call_to_trace_dict(t: Any) -> dict[str, Any]:
    if isinstance(t, dict):
        out = dict(t)
        if "args" in out:
            out["args"] = _truncate_nested(out["args"])
        return out
    return {
        "name": getattr(t, "name", None),
        "args": _truncate_nested(getattr(t, "args", None)),
        "id": getattr(t, "id", None),
    }


def serialize_messages_for_trace(messages: list) -> list[dict[str, Any]]:
    """Convert LangChain messages to JSON-serializable trace dicts."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"type": "human", "content": _content_to_trace_str(m.content)})
        elif isinstance(m, AIMessage):
            row: dict[str, Any] = {"type": "ai", "content": _content_to_trace_str(m.content)}
            usage = extract_token_usage(m)
            if usage.get("total_tokens"):
                row["token_usage"] = usage
            tc = getattr(m, "tool_calls", None)
            if tc:
                row["tool_calls"] = [_tool_call_to_trace_dict(x) for x in tc]
            out.append(row)
        elif isinstance(m, ToolMessage):
            out.append({
                "type": "tool",
                "name": getattr(m, "name", None),
                "tool_call_id": getattr(m, "tool_call_id", None),
                "content": _content_to_trace_str(m.content),
            })
        elif isinstance(m, SystemMessage):
            out.append({"type": "system", "content": _content_to_trace_str(m.content)})
        else:
            out.append({"type": type(m).__name__, "content": _content_to_trace_str(getattr(m, "content", ""))})
    return out


def _infer_feasible_if_replay_succeeded(ctx: PbtToolContext) -> None:
    """
    If the agent hit the step budget without calling finish_pbt_agent, do not infer
    feasibility from replay success alone. In strengthening, feasible=True means
    ready for downstream differential validation, not merely a valid replay harness.
    """
    sess = ctx.session
    if sess.finished:
        return
    if not sess.last_replay_ok:
        return
    if not sess.generation_plan:
        return
    if not (sess.harness_patch or "").strip():
        return
    es = sess.execution_summary or {}
    if es.get("replay_success") is False:
        return
    sess.log_attempt("finish_not_inferred", {
        "reason": "replay succeeded, but feasible=True requires oracle sanity evidence and an explicit finish decision",
    })
    _LOG_REACT.info("not inferring feasible=true from replay success alone")


def _log_react_new_messages(messages: list, prev_len: int, *, iteration: int) -> None:
    block_lines: list[str] = []
    block_lines.append("─" * 62)
    block_lines.append(f"[ReAct iteration {iteration}]  ({len(messages) - prev_len} new message(s))")

    for m in messages[prev_len:]:
        if isinstance(m, AIMessage):
            tc = getattr(m, "tool_calls", None) or []
            if tc:
                block_lines.append(f"  assistant  tool_calls={len(tc)}")
                for j, t in enumerate(tc, 1):
                    name = t.get("name", "?")
                    args = t.get("args")
                    if isinstance(args, dict):
                        arg_s = json.dumps(args, ensure_ascii=False, indent=2)
                    elif isinstance(args, str):
                        arg_s = args
                    else:
                        arg_s = json.dumps(args, ensure_ascii=False, indent=2) if args is not None else ""
                    if len(arg_s) > 12000:
                        arg_s = arg_s[:12000] + "\n... [args truncated]"
                    block_lines.append(f"    · call {j}/{len(tc)}  {name}")
                    block_lines.append(textwrap.indent(arg_s, "        "))
            else:
                c = str(m.content or "").strip()
                if c:
                    block_lines.append("  assistant  (text only, no tool_calls)")
                    cap = c if len(c) <= 3500 else c[:3500] + "\n    ... [content truncated]"
                    block_lines.append(textwrap.indent(cap, "    "))
        elif isinstance(m, ToolMessage):
            name = getattr(m, "name", None) or "?"
            body = str(m.content or "")
            block_lines.append(f"  result  tool={name!r}  chars={len(body)}")
            cap = body if len(body) <= 10000 else body[:10000] + "\n... [body truncated]"
            block_lines.append(textwrap.indent(cap, "    "))
        elif isinstance(m, HumanMessage):
            c = str(m.content or "").strip()
            if c:
                block_lines.append("  human_message  (preview)")
                cap = c if len(c) <= 2000 else c[:2000] + "..."
                block_lines.append(textwrap.indent(cap, "    "))

    block_lines.append("")
    _LOG_REACT.info("\n".join(block_lines))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _message_summary(m: Any) -> dict[str, Any]:
    if isinstance(m, AIMessage):
        tool_calls = getattr(m, "tool_calls", None) or []
        return {
            "type": "ai",
            "content_chars": len(_content_to_trace_str(m.content)),
            "tool_calls": [
                {
                    "name": t.get("name") if isinstance(t, dict) else getattr(t, "name", None),
                    "id": t.get("id") if isinstance(t, dict) else getattr(t, "id", None),
                }
                for t in tool_calls
            ],
        }
    if isinstance(m, ToolMessage):
        return {
            "type": "tool",
            "name": getattr(m, "name", None),
            "tool_call_id": getattr(m, "tool_call_id", None),
            "content_chars": len(_content_to_trace_str(m.content)),
        }
    if isinstance(m, HumanMessage):
        return {"type": "human", "content_chars": len(_content_to_trace_str(m.content))}
    if isinstance(m, SystemMessage):
        return {"type": "system", "content_chars": len(_content_to_trace_str(m.content))}
    return {"type": type(m).__name__, "content_chars": len(_content_to_trace_str(getattr(m, "content", "")))}


def _write_react_live_snapshot(
    ctx: PbtToolContext,
    messages: list,
    *,
    iteration: int,
    prev_len: int,
    event: str,
) -> None:
    """Persist enough live state to diagnose runs killed by an outer timeout."""
    root = ctx.output_dir
    if root is None:
        return

    now = time.time()
    trajectory = serialize_messages_for_trace(messages)
    ctx.session.message_history = list(messages)
    ctx.session.trajectory = trajectory

    new_messages = messages[prev_len:]
    last_message = messages[-1] if messages else None
    heartbeat = {
        "event": event,
        "time_unix": now,
        "instance_id": ctx.instance.get("instance_id", "unknown"),
        "iteration": iteration,
        "n_messages": len(messages),
        "n_new_messages": len(new_messages),
        "last_message": _message_summary(last_message) if last_message is not None else None,
        "finished": ctx.session.finished,
        "feasible": ctx.session.feasible,
        "failure_stage": ctx.session.failure_stage,
        "failure_reason": ctx.session.failure_reason,
        "attempt_log_count": len(ctx.session.attempt_logs),
        "last_replay_ok": ctx.session.last_replay_ok,
        "last_corpus_ok": ctx.session.last_corpus_ok,
    }

    try:
        root.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(root / "trajectory.partial.json", trajectory)
        _atomic_write_json(root / "synthesizer_log.partial.json", ctx.session.attempt_logs)
        _atomic_write_json(root / "pbt_heartbeat.json", heartbeat)

        progress = {
            **heartbeat,
            "new_messages": [_message_summary(m) for m in new_messages],
        }
        with (root / "react_progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(progress, ensure_ascii=False, default=str) + "\n")
            f.flush()
    except OSError as e:
        _LOG_REACT.warning("failed to write live react snapshot to %s: %s", root, e)


def run_programmatic_pbt_validation(ctx: PbtToolContext) -> None:
    """No-LLM path: apply → build → generate_corpus → replay; set feasible / failure_stage."""
    sess = ctx.session
    inst = ctx.instance
    if not (ctx.docker_image or "").strip():
        sess.feasible = False
        sess.failure_stage = "patch_apply"
        sess.failure_reason = "no docker image configured"
        return

    harness = (sess.harness_patch or inst.get("harness_patch") or "").strip()
    sess.harness_patch = harness
    if not harness:
        sess.feasible = False
        sess.failure_stage = "patch_apply"
        sess.failure_reason = "empty harness_patch"
        return

    plan = sess.generation_plan or inst.get("generation_plan") or {}
    replay_spec = plan.get("replay_spec") or {}
    build_cmd = ctx.build_cmd or replay_spec.get("build_cmd", "")
    corpus_gen_cmd = ctx.corpus_gen_cmd or replay_spec.get("corpus_cmd", "")
    replay_cmd = ctx.replay_cmd or replay_spec.get("replay_cmd", "")

    for stage in ("apply_patch", "build", "generate_corpus", "replay"):
        timeout = ctx.budget.max_build_time
        if stage in ("generate_corpus", "replay"):
            timeout = ctx.budget.max_execute_pbt_time
        _LOG_PROG.info("programmatic docker stage=%s timeout=%ss", stage, timeout)
        code, out, err = run_docker_stage(
            image=ctx.docker_image,
            container_repo=ctx.container_repo,
            patch_dir=ctx.patch_dir,
            golden_patch=inst.get("golden_patch") or "",
            harness_patch=harness,
            stage=stage,
            build_cmd=build_cmd,
            corpus_gen_cmd=corpus_gen_cmd,
            replay_cmd=replay_cmd,
            timeout=timeout,
        )
        sess.last_run_result = {
            "stage": stage,
            "exit_code": code,
            "stdout": out[-8000:],
            "stderr": err[-8000:],
        }
        sess.log_attempt("programmatic_run", {"stage": stage, "exit_code": code})
        if code != 0:
            sess.feasible = False
            sess.failure_stage = stage
            sess.failure_reason = (err or out)[-4000:]
            return
        if stage == "generate_corpus":
            sess.last_corpus_ok = True
        elif stage == "replay":
            sess.last_replay_ok = True

    sess.execution_summary.setdefault("programmatic", True)
    sess.feasible = True
    sess.failure_stage = None
    sess.failure_reason = None


def run_single_pbt_react_agent(ctx: PbtToolContext, feedback: str | None = None) -> None:
    """LLM ReAct loop until finish_pbt_agent or recursion limit."""
    llm = get_pbt_llm()
    if not llm:
        ctx.session.feasible = False
        ctx.session.failure_stage = "environment"
        ctx.session.failure_reason = "Set OPENAI_API_KEY or DEEPSEEK_API_KEY"
        return

    tools = make_pbt_tools(ctx)
    agent = create_react_agent(llm, tools, prompt=SINGLE_PBT_SYSTEM)
    inst = ctx.instance
    user = SINGLE_PBT_TASK_USER.format(
        instance_id=inst.get("instance_id", "unknown"),
        container_repo=ctx.container_repo,
        docker_image=ctx.docker_image or "(none)",
    )
    if ctx.session.message_history:
        messages = list(ctx.session.message_history)
        if feedback:
            messages.append(HumanMessage(content=feedback))
    else:
        messages = [HumanMessage(content=user)]
        if feedback:
            messages.append(HumanMessage(content=feedback))

    ctx.session.finished = False
    ctx.session.feasible = None
    ctx.session.failure_stage = None
    ctx.session.failure_reason = None
    ctx.session.last_replay_ok = False
    ctx.session.last_corpus_ok = False
    budget = ctx.budget
    agent_state: dict = {}
    _LOG_REACT.info(
        "single_pbt_react_agent start instance_id=%s recursion_limit=%s",
        inst.get("instance_id", "unknown"),
        budget.react_recursion_limit,
    )
    n_updates = 0
    try:
        prev_msg_len = max(0, len(messages) - (1 if feedback else len(messages)))
        for state in agent.stream(
            {"messages": messages},
            config={"recursion_limit": budget.react_recursion_limit},
            stream_mode="values",
        ):
            agent_state = state
            n_updates += 1
            msgs = state.get("messages", [])
            _log_react_new_messages(msgs, prev_msg_len, iteration=n_updates)
            _write_react_live_snapshot(
                ctx,
                msgs,
                iteration=n_updates,
                prev_len=prev_msg_len,
                event="stream_update",
            )
            prev_msg_len = len(msgs)
        _LOG_REACT.info(
            "single_pbt_react_agent stream finished: state_updates=%d messages=%d",
            n_updates,
            len(agent_state.get("messages", [])),
        )
        _infer_feasible_if_replay_succeeded(ctx)
        ctx.session.execution_summary["llm_token_usage"] = sum_message_token_usage(agent_state.get("messages", []))
        ctx.session.execution_summary["react_state_updates"] = n_updates
        ctx.session.message_history = list(agent_state.get("messages", []))
        ctx.session.trajectory = serialize_messages_for_trace(agent_state.get("messages", []))
        _write_react_live_snapshot(
            ctx,
            agent_state.get("messages", []),
            iteration=n_updates,
            prev_len=len(agent_state.get("messages", [])),
            event="stream_finished",
        )
    except Exception as e:
        ctx.session.feasible = False
        ctx.session.failure_stage = "single_pbt_agent"
        ctx.session.failure_reason = str(e)
        ctx.session.log_attempt("react_error", {"error": str(e)})
        ctx.session.execution_summary["llm_token_usage"] = sum_message_token_usage(agent_state.get("messages", []))
        ctx.session.message_history = list(agent_state.get("messages", []))
        ctx.session.trajectory = serialize_messages_for_trace(agent_state.get("messages", []))
        _write_react_live_snapshot(
            ctx,
            agent_state.get("messages", []),
            iteration=n_updates,
            prev_len=len(agent_state.get("messages", [])),
            event="exception",
        )
        return

    msgs = agent_state.get("messages", [])
    if not ctx.session.finished:
        ctx.session.feasible = False
        ctx.session.failure_stage = "single_pbt_agent"
        ctx.session.failure_reason = "finish_pbt_agent not called before step budget"
        last_ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)
        if last_ai and not getattr(last_ai, "tool_calls", None):
            ctx.session.failure_reason += " (agent stopped without finish_pbt_agent)"
        _write_react_live_snapshot(
            ctx,
            msgs,
            iteration=n_updates,
            prev_len=len(msgs),
            event="step_budget_exhausted",
        )


def prepare_tool_context(
    instance: dict,
    project_root: str,
    *,
    docker_image: str,
    container_repo: str,
    build_cmd: str = "",
    corpus_gen_cmd: str = "",
    replay_cmd: str = "",
    output_dir: str | Path | None = None,
) -> PbtToolContext:
    patch_dir = Path(tempfile.mkdtemp(prefix="brata_pbt_patches_"))
    budget = load_budget_from_env()
    return PbtToolContext(
        instance=instance,
        project_root=project_root,
        output_dir=Path(output_dir) if output_dir else None,
        patch_dir=patch_dir,
        docker_image=docker_image,
        container_repo=container_repo,
        build_cmd=build_cmd,
        corpus_gen_cmd=corpus_gen_cmd,
        replay_cmd=replay_cmd,
        budget=budget,
        session=PbtSession(),
    )
