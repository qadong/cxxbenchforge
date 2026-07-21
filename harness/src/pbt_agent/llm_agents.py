"""Property / Codegen LLM invocations (no placeholder patches)."""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .prompts import DEPS_AGENT_SYSTEM, PROPERTY_AGENT_SYSTEM
from .properties import validate_pbt_properties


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


def invoke_property_agent(instance: dict[str, Any], llm: ChatOpenAI) -> dict[str, Any]:
    issue = (instance.get("issue_description") or "")[:12000]
    golden = (instance.get("golden_patch") or "")[:8000]
    t0 = (instance.get("test_patch") or "")[:8000]
    iid = instance.get("instance_id", "unknown")
    human = (
        f"instance_id: {iid}\n\n"
        f"## issue_description\n{issue}\n\n"
        f"## golden_patch (unified diff excerpt)\n{golden}\n\n"
        f"## test_patch (T0 excerpt)\n{t0}\n\n"
        'Respond with a single JSON object only (schema_version "1", properties array).'
    )
    msg = llm.invoke(
        [SystemMessage(content=PROPERTY_AGENT_SYSTEM), HumanMessage(content=human)]
    )
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    doc = _extract_json_object(content)
    if doc.get("schema_version") != "1":
        doc["schema_version"] = "1"
    if not doc.get("instance_id"):
        doc["instance_id"] = iid
    errs = validate_pbt_properties(doc)
    if errs:
        raise ValueError("Property Agent JSON failed validation: " + "; ".join(errs))
    return doc


def invoke_deps_agent(stderr: str, stdout: str, existing_build_sh: str, llm: ChatOpenAI) -> str:
    human = (
        f"## compiler/linker stderr\n{stderr[-8000:]}\n\n"
        f"## stdout tail\n{(stdout or '')[-4000:]}\n\n"
        f"## current build.sh (append to this, do not repeat shebang if already present)\n{existing_build_sh[-4000:]}\n"
    )
    msg = llm.invoke(
        [SystemMessage(content=DEPS_AGENT_SYSTEM), HumanMessage(content=human)]
    )
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    # shell snippet may be in ```bash
    fence = re.search(r"```(?:bash|sh|shell)?\s*([\s\S]*?)```", content)
    if fence:
        return fence.group(1).strip() + "\n"
    return content.strip() + "\n"
