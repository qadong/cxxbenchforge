"""Budget / timeout defaults for single_pbt_agent (env-overridable)."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _i(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class PbtBudget:
    max_agent_iterations: int
    max_build_time: int
    max_execute_pbt_time: int
    max_trials: int
    max_differential_time: int
    react_recursion_limit: int


def load_budget_from_env() -> PbtBudget:
    return PbtBudget(
        max_agent_iterations=_i("BRATA_PBT_MAX_AGENT_ITERATIONS", 128),
        max_build_time=_i("BRATA_PBT_MAX_BUILD_TIME", 3600),
        max_execute_pbt_time=_i("BRATA_PBT_MAX_EXECUTE_PBT_TIME", 3600),
        max_trials=_i("BRATA_PBT_MAX_TRIALS", 1000),
        max_differential_time=_i("BRATA_PBT_MAX_DIFFERENTIAL_TIME", 3600),
        react_recursion_limit=_i("BRATA_PBT_RECURSION_LIMIT", 256),
    )
