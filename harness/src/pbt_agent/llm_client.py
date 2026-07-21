"""LLM factory for PBT agents (OpenAI-compatible: OpenAI or DeepSeek)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def get_pbt_llm(*, temperature: float | None = None) -> Optional[ChatOpenAI]:
    """
    Resolve LLM from environment (first match wins):

    - OPENAI_API_KEY → OpenAI API, model BRATA_PBT_MODEL (default gpt-4o-mini)
    - DEEPSEEK_API_KEY → DeepSeek, model BRATA_PBT_MODEL (default deepseek-chat)
    """
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        model = os.getenv("BRATA_PBT_MODEL", "gpt-4o-mini").strip()
        base = os.getenv("OPENAI_BASE_URL", "").strip() or None
        temp = float(os.getenv("BRATA_PBT_TEMPERATURE", "0.2")) if temperature is None else float(temperature)
        kw: dict = {"model": model, "api_key": openai_key, "temperature": temp}
        if base:
            kw["base_url"] = base
        return ChatOpenAI(**kw)

    ds = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if ds:
        model = os.getenv("BRATA_PBT_MODEL", "deepseek-chat").strip()
        return ChatOpenAI(
            model=model,
            api_key=ds,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip(),
            temperature=float(os.getenv("BRATA_PBT_TEMPERATURE", "0.2")) if temperature is None else float(temperature),
        )

    return None
