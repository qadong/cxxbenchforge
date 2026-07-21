"""Load and validate generation_plan (schema v2) documents."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_SCHEMA: dict[str, Any] | None = None

_VALID_GENERATION_MODES = frozenset(
    {"property_guided", "seed_mutation", "existing_test_lifting", "type_driven", "grammar_based"}
)
_VALID_ORACLE_COMPARES = frozenset(
    {"exact", "numeric_tolerance", "exception_type_match", "status_only", "serialize_eq"}
)


def _schema_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "schemas" / "generation_plan.schema.json"


def load_schema() -> dict[str, Any]:
    global _SCHEMA
    if _SCHEMA is None:
        with open(_schema_path(), "r", encoding="utf-8") as f:
            _SCHEMA = json.load(f)
    return _SCHEMA


def validate_generation_plan(doc: Any) -> list[str]:
    """Return a list of validation error messages; empty list means valid."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be an object"]

    if doc.get("schema_version") != "2":
        errors.append('schema_version must be "2"')

    mode = doc.get("generation_mode")
    if mode not in _VALID_GENERATION_MODES:
        errors.append(
            f"generation_mode must be one of {sorted(_VALID_GENERATION_MODES)}, got {mode!r}"
        )

    if not isinstance(doc.get("input_domain"), dict):
        errors.append("input_domain must be a non-empty object")

    oracle = doc.get("oracle_spec")
    if not isinstance(oracle, dict):
        errors.append("oracle_spec must be an object")
    else:
        compare = oracle.get("compare")
        if compare not in _VALID_ORACLE_COMPARES:
            errors.append(
                f"oracle_spec.compare must be one of {sorted(_VALID_ORACLE_COMPARES)}, got {compare!r}"
            )
        if compare == "numeric_tolerance":
            if oracle.get("abs_tol") is None and oracle.get("rel_tol") is None:
                errors.append(
                    "oracle_spec: numeric_tolerance requires at least abs_tol or rel_tol"
                )

    replay = doc.get("replay_spec")
    if not isinstance(replay, dict):
        errors.append("replay_spec must be an object")
    else:
        for req in ("inject_via", "corpus_cmd", "replay_cmd", "build_cmd"):
            if not replay.get(req):
                errors.append(f"replay_spec.{req} is required and must be non-empty")
        if replay.get("inject_via") != "file":
            errors.append('replay_spec.inject_via must be "file"')

    return errors


def load_generation_plan_from_path(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    err = validate_generation_plan(doc)
    if err:
        raise ValueError("Invalid generation_plan: " + "; ".join(err))
    return doc


def extract_generation_plan_from_instance(instance: dict[str, Any]) -> dict[str, Any] | None:
    """Return embedded generation_plan object if present and valid, else None."""
    raw = instance.get("generation_plan")
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None
    if validate_generation_plan(raw):
        return None
    return raw
