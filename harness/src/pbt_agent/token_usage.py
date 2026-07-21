"""Small helpers for extracting token usage from LangChain messages."""
from __future__ import annotations

from typing import Any


def extract_token_usage(message: Any) -> dict[str, int]:
    """Return normalized token usage for one LLM message when provider metadata exists."""
    out = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        out["input_tokens"] += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out["output_tokens"] += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        out["total_tokens"] += int(usage.get("total_tokens") or 0)

    meta = getattr(message, "response_metadata", None)
    token_usage = meta.get("token_usage") if isinstance(meta, dict) else None
    if isinstance(token_usage, dict):
        out["input_tokens"] += int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
        out["output_tokens"] += int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
        out["total_tokens"] += int(token_usage.get("total_tokens") or 0)

    if out["total_tokens"] == 0:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
    return out


def add_token_usage(total: dict[str, int], usage: dict[str, int]) -> dict[str, int]:
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        total[key] = int(total.get(key) or 0) + int(usage.get(key) or 0)
    return total


def sum_message_token_usage(messages: list[Any]) -> dict[str, int]:
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for message in messages:
        add_token_usage(total, extract_token_usage(message))
    return total
