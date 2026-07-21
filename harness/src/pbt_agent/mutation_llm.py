"""Single-shot LLM mutator for weak mutation testing (golden patch → buggy variants)."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .prompts import MUTATION_PATCH_GENERATOR_SYSTEM


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    return json.loads(text[start : end + 1])


def _failure_modes_block(instance: dict[str, Any]) -> str:
    plan = instance.get("generation_plan")
    if not isinstance(plan, dict):
        return "(none — use issue + golden patch to infer plausible failure modes)"
    fm = plan.get("failure_modes_targeted")
    if fm is None:
        return "(none in generation_plan — infer from issue)"
    if isinstance(fm, str):
        return fm[:4000]
    if isinstance(fm, list):
        lines = []
        for x in fm[:40]:
            if isinstance(x, str):
                lines.append(f"- {x}")
            elif isinstance(x, dict):
                lines.append(json.dumps(x, ensure_ascii=False)[:500])
            else:
                lines.append(str(x)[:500])
        return "\n".join(lines) if lines else "(empty list)"
    return str(fm)[:4000]


def _looks_like_unified_diff(patch: str) -> bool:
    if not patch or len(patch.strip()) < 20:
        return False
    return bool(
        re.search(r"^diff --git ", patch, re.MULTILINE)
        or re.search(r"^--- a/", patch, re.MULTILINE)
        or re.search(r"^\+\+\+ b/", patch, re.MULTILINE)
    )


def invoke_llm_mutation_variants(
    instance: dict[str, Any],
    golden_patch: str,
    llm: ChatOpenAI,
    *,
    n_variants: int | None = None,
) -> list[tuple[str, str]]:
    """
    One LLM call that returns up to ``n_variants`` mutate decisions with unified diffs.

    Returns (label, mutated_full_patch) pairs; skips no_mutation entries and invalid diffs.
    """
    count = n_variants
    if count is None:
        count = int(os.getenv("BRATA_MUTATION_LLM_COUNT", "3"))
    count = max(1, min(count, 8))

    iid = instance.get("instance_id", "unknown")
    issue = (instance.get("issue_description") or "")[:10000]
    golden = (golden_patch or "")[:14000]
    fm = _failure_modes_block(instance)

    sys = (
        MUTATION_PATCH_GENERATOR_SYSTEM
        + f"\n\nYou MUST return exactly {count} entries in the \"mutations\" array "
        "(use no_mutation for a slot if needed). Each mutate entry must use a distinct "
        "mutation_type or target site when possible."
    )
    human = (
        f"instance_id: {iid}\n\n"
        f"## failure_modes_targeted (from plan or inferred)\n{fm}\n\n"
        f"## issue_description\n{issue}\n\n"
        f"## golden_patch (unified diff)\n{golden}\n"
    )
    try:
        msg = llm.invoke([SystemMessage(content=sys), HumanMessage(content=human)])
    except Exception:  # noqa: BLE001
        return []

    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    try:
        doc = _extract_json_object(content)
    except (json.JSONDecodeError, ValueError):
        return []

    raw_list = doc.get("mutations")
    if not isinstance(raw_list, list):
        return []

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    norm_golden = golden_patch if golden_patch.endswith("\n") else (golden_patch + "\n" if golden_patch else "")

    for i, item in enumerate(raw_list):
        if not isinstance(item, dict):
            continue
        if item.get("decision") != "mutate":
            continue
        diff = item.get("unified_diff")
        if not isinstance(diff, str) or not diff.strip():
            continue
        diff = diff if diff.endswith("\n") else diff + "\n"
        if not _looks_like_unified_diff(diff):
            continue
        if diff in seen:
            continue
        if norm_golden and diff == norm_golden:
            continue
        seen.add(diff)
        mtype = item.get("mutation_type")
        label = f"llm:{mtype}" if isinstance(mtype, str) and mtype.strip() else f"llm:variant_{i + 1}"
        out.append((label[:120], diff))
        if len(out) >= count:
            break

    return out
