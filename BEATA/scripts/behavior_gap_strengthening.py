#!/usr/bin/env python3
"""Strengthen behavior gaps discovered by survived mutants.

Pipeline:
  survivors.jsonl
    -> group by instance_id
    -> instance-level behavior_gap.json
    -> four strategy-specific PBT runs per target survivor or instance group
    -> matrix.json / matrix.csv / matrix.jsonl
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pbt_agent.llm_client import get_pbt_llm
from src.pbt_agent.token_usage import extract_token_usage


STRATEGIES = [
    "metamorphic_property",
    "input_family_expansion",
    "negative_or_error_contract",
    "concrete_regression",
]


STRATEGY_GUIDANCE = {
    "metamorphic_property": (
        "Prefer this when a stable invariant or relation exists: round-trip, idempotence, "
        "equivalent transformations, commutativity/order invariance, composed-vs-direct behavior. "
        "Generate property-style cases over a behavior class."
    ),
    "input_family_expansion": (
        "Use this when no strong invariant exists but input dimensions are clear. Generate multiple "
        "variants across dimensions such as order, boundary values, empty/missing values, duplicates, "
        "nesting, whitespace, encoding, and type combinations."
    ),
    "negative_or_error_contract": (
        "Use this for invalid input, error handling, rejection, exceptions, error codes, close/status "
        "behavior, malformed inputs, or invalid state transitions."
    ),
    "concrete_regression": (
        "Use this only when the behavior gap cannot be generalized yet. Generate the smallest clear "
        "regression case, but avoid checking implementation internals or patch-specific details."
    ),
}


BEHAVIOR_GAP_SYSTEM = """You extract behavior-level test gaps from survived mutants.

The survived mutants are evidence that the original suite missed one or more
behavior classes. Do not overfit to a single mutant implementation. Group related
mutants into behavior-level gaps and infer the observables tests should assert.

Return ONLY valid JSON:
{
  "behavior_gap_id": "short_stable_id",
  "summary": "...",
  "behavior_gaps": [
    {
      "gap_id": "short_stable_id",
      "missing_behavior": "...",
      "observable": "...",
      "input_dimensions": ["..."],
      "edge_cases": ["..."],
      "invariant_or_contract": "...",
      "evidence_survivor_ids": ["..."]
    }
  ],
  "mutant_trigger_requirements": [
    {
      "survivor_id": "...",
      "changed_surface": "file/function/condition touched by this mutant",
      "trigger_input_family": "input family that should exercise this mutant",
      "expected_divergence": "observable that should differ from the mutant if the oracle is strong"
    }
  ],
  "why_original_suite_missed_it": "...",
  "recommended_strategy_order": [
    "metamorphic_property",
    "input_family_expansion",
    "negative_or_error_contract",
    "concrete_regression"
  ],
  "anti_overfit_rules": ["..."]
}
"""


def _patch_focus(patch: str) -> dict[str, Any]:
    files: list[str] = []
    functions: list[str] = []
    removed: list[str] = []
    added: list[str] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                files.append(parts[3][2:] if parts[3].startswith("b/") else parts[3])
        elif line.startswith("+++ "):
            p = line[4:].strip()
            if p != "/dev/null":
                files.append(p[2:] if p.startswith("b/") else p)
        elif line.startswith("@@"):
            m = re.search(r"@@.*@@\s*(.*)", line)
            if m and m.group(1).strip():
                functions.append(m.group(1).strip())
        elif line.startswith("-") and not line.startswith("---"):
            s = line[1:].strip()
            if s:
                removed.append(s[:240])
        elif line.startswith("+") and not line.startswith("+++"):
            s = line[1:].strip()
            if s:
                added.append(s[:240])
    return {
        "files": files[:4],
        "functions": functions[:6],
        "removed_lines": removed[:8],
        "added_lines": added[:8],
    }


def _mutant_trigger_requirements(
    survivors: list[dict[str, Any]],
    mutant_patches: dict[str, str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, survivor in enumerate(survivors):
        sid = _survivor_id(survivor, i)
        focus = _patch_focus(mutant_patches.get(sid, ""))
        out.append(
            {
                "survivor_id": sid,
                "changed_surface": {
                    "files": focus["files"],
                    "functions": focus["functions"],
                },
                "mutant_delta": {
                    "removed_lines": focus["removed_lines"],
                    "added_lines": focus["added_lines"],
                },
                "trigger_input_family": (
                    "Choose inputs that force execution through the changed surface and make the removed vs added "
                    "condition produce different public behavior."
                ),
                "expected_divergence": (
                    "Golden and mutant should differ in returned value, status, exception, serialized output, "
                    "case count, or another externally visible oracle."
                ),
            }
        )
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_survivors(path: Path) -> list[dict[str, Any]]:
    if path.name == "report.json":
        report = json.loads(path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for inst in report.get("instances", []):
            base = {
                "instance_id": inst.get("instance_id"),
                "project_name": inst.get("project_name"),
                "docker_image": inst.get("docker_image"),
                "container_repo": inst.get("container_repo"),
                "suite_cmd": inst.get("suite_cmd"),
            }
            for cand in inst.get("candidates", []):
                if cand.get("verdict") == "survived":
                    out.append({**base, **cand})
        return out
    return _read_jsonl(path)


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:140] or "unknown"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_dataset_index(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("instance_id")): row for row in _read_jsonl(path) if row.get("instance_id")}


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


def _read_patch(path_text: str) -> str:
    p = Path(path_text)
    if not p.is_absolute():
        p = ROOT / p
    return p.read_text(encoding="utf-8", errors="replace")


def _survivor_id(survivor: dict[str, Any], index: int = 0) -> str:
    return _safe(str(survivor.get("id") or f"survivor_{index + 1}"))


def _group_survivors(survivors: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for survivor in survivors:
        iid = str(survivor.get("instance_id") or "")
        if not iid:
            continue
        grouped.setdefault(iid, []).append(survivor)
    return list(grouped.items())


def _parse_source_limits(text: str) -> dict[str, int]:
    limits: dict[str, int] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"source limit must be source=N, got {item!r}")
        source, value = item.split("=", 1)
        source = source.strip()
        if not source:
            raise ValueError(f"source limit has empty source: {item!r}")
        n = int(value.strip())
        if n < 0:
            raise ValueError(f"source limit must be >= 0, got {item!r}")
        limits[source] = n
    return limits


def _apply_source_limits(group: list[dict[str, Any]], limits: dict[str, int]) -> list[dict[str, Any]]:
    if not limits:
        return group
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for survivor in group:
        source = str(survivor.get("source") or "")
        limit = limits.get(source)
        if limit is None:
            kept.append(survivor)
            continue
        used = counts.get(source, 0)
        if used >= limit:
            continue
        counts[source] = used + 1
        kept.append(survivor)
    return kept


def _model_patch_candidates(instance: dict[str, Any], sources: list[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for source in sources:
        source = source.strip()
        if not source:
            continue
        success_key = f"{source}_repair_success"
        patch_key = f"{source}_patch"
        patch = instance.get(patch_key)
        if instance.get(success_key) is True and isinstance(patch, str) and patch.strip():
            candidates.append(
                {
                    "name": source,
                    "source": source,
                    "description": f"{source} plausible patch from dataset",
                    "patch": patch,
                    "candidate_kind": "model_plausible_patch",
                }
            )
    return candidates


def _candidate_specs(
    *,
    instance: dict[str, Any],
    survivors: list[dict[str, Any]],
    model_patch_sources: list[str],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for i, survivor in enumerate(survivors):
        sid = _survivor_id(survivor, i)
        candidates.append(
            {
                "name": sid,
                "patch_path": str((ROOT / str(survivor["candidate_patch_path"])).resolve()),
                "source": survivor.get("source"),
                "description": survivor.get("description"),
                "candidate_kind": "survived_mutant",
            }
        )
    existing = {str(c["name"]) for c in candidates}
    for candidate in _model_patch_candidates(instance, model_patch_sources):
        if str(candidate["name"]) not in existing:
            candidates.append(candidate)
            existing.add(str(candidate["name"]))
    return candidates


def _fallback_behavior_gap(instance: dict[str, Any], survivors: list[dict[str, Any]], mutant_patches: dict[str, str]) -> dict[str, Any]:
    iid = str(instance.get("instance_id") or "unknown")
    ids = [_survivor_id(s, i) for i, s in enumerate(survivors)]
    descriptions = [
        str(s.get("description") or s.get("id") or f"survived mutant {i + 1}")
        for i, s in enumerate(survivors)
    ]
    return {
        "behavior_gap_id": _safe(f"{iid}_survived_mutants"),
        "summary": "Original suite did not reject one or more plausible survived mutants for this instance.",
        "behavior_gaps": [
            {
                "gap_id": _safe(f"{iid}_survivor_group"),
                "missing_behavior": "; ".join(descriptions[:6]),
                "observable": "Externally visible API output, status, exception, serialized value, or error behavior affected by the patches.",
                "input_dimensions": ["normal case", "boundary case", "mutant-triggering case"],
                "edge_cases": ["empty/missing value", "boundary value", "alternate ordering"],
                "invariant_or_contract": "Golden behavior should remain stable across a small family of inputs and differ from survived mutants on the missing behavior.",
                "evidence_survivor_ids": ids,
            }
        ],
        "why_original_suite_missed_it": "The suite passed both golden and survived mutant, indicating missing or weak assertions for this behavior.",
        "recommended_strategy_order": list(STRATEGIES),
        "anti_overfit_rules": [
            "Do not assert implementation details from the mutant patch.",
            "Prefer multiple input variants when possible.",
            "Use survived mutants only as validation guardrails for behavior-level tests.",
        ],
        "fallback": True,
        "survivor_ids": ids,
        "mutant_patch_excerpts": {k: v[:1500] for k, v in mutant_patches.items()},
        "mutant_trigger_requirements": _mutant_trigger_requirements(survivors, mutant_patches),
    }


def _generate_behavior_gap(instance: dict[str, Any], survivors: list[dict[str, Any]], mutant_patches: dict[str, str]) -> dict[str, Any]:
    llm = get_pbt_llm()
    if llm is None:
        return _fallback_behavior_gap(instance, survivors, mutant_patches)
    issue = str(instance.get("issue_description") or instance.get("problem_statement") or "")[:10000]
    golden = str(instance.get("golden_patch") or "")[:12000]
    test_patch = str(instance.get("test_patch") or "")[:6000]
    survivor_docs = []
    for i, survivor in enumerate(survivors):
        sid = _survivor_id(survivor, i)
        survivor_docs.append(
            {
                "survivor_id": sid,
                "source": survivor.get("source"),
                "description": survivor.get("description"),
                "patch_excerpt": mutant_patches.get(sid, "")[:6000],
            }
        )
    prompt = (
        f"instance_id: {instance.get('instance_id')}\n"
        f"n_survived_mutants: {len(survivors)}\n\n"
        f"## issue_description\n{issue}\n\n"
        f"## golden_patch\n{golden}\n\n"
        f"## survived_mutants\n{json.dumps(survivor_docs, indent=2, ensure_ascii=False)}\n\n"
        f"## original_test_patch_excerpt\n{test_patch}\n"
    )
    llm_t0 = time.monotonic()
    try:
        msg = llm.invoke([SystemMessage(content=BEHAVIOR_GAP_SYSTEM), HumanMessage(content=prompt)])
        usage = extract_token_usage(msg)
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        doc = _extract_json_object(text)
    except Exception as exc:  # noqa: BLE001
        doc = _fallback_behavior_gap(instance, survivors, mutant_patches)
        doc["llm_error"] = str(exc)
        doc["gap_source"] = "fallback"
        doc["behavior_gap_llm_runtime_sec"] = round(time.monotonic() - llm_t0, 3)
        return doc
    for key, val in _fallback_behavior_gap(instance, survivors, mutant_patches).items():
        doc.setdefault(key, val)
    if not isinstance(doc.get("behavior_gaps"), list):
        doc["behavior_gaps"] = _fallback_behavior_gap(instance, survivors, mutant_patches)["behavior_gaps"]
    doc["mutant_trigger_requirements"] = _mutant_trigger_requirements(survivors, mutant_patches)
    order = doc.get("recommended_strategy_order")
    if not isinstance(order, list):
        doc["recommended_strategy_order"] = list(STRATEGIES)
    doc["gap_source"] = "llm"
    doc["fallback"] = False
    doc["behavior_gap_llm_runtime_sec"] = round(time.monotonic() - llm_t0, 3)
    doc["behavior_gap_llm_token_usage"] = usage
    return doc


def _oracle_specs(gap: dict[str, Any], strategy: str, target_survivor_ids: list[str] | None = None) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i, bg in enumerate(gap.get("behavior_gaps") or [], start=1):
        if not isinstance(bg, dict):
            continue
        specs.append(
            {
                "oracle_id": _safe(str(bg.get("gap_id") or f"gap_{i}")),
                "strategy": strategy,
                "observable": bg.get("observable") or "Externally visible output/status/exception behavior.",
                "golden_expected_behavior": bg.get("invariant_or_contract") or bg.get("missing_behavior"),
                "input_dimensions": bg.get("input_dimensions") or [],
                "edge_cases": bg.get("edge_cases") or [],
                "must_kill_survivors": target_survivor_ids or bg.get("evidence_survivor_ids") or gap.get("survivor_ids") or [],
                "oracle_type": {
                    "metamorphic_property": "relation_or_invariant",
                    "input_family_expansion": "family_expected_behavior",
                    "negative_or_error_contract": "error_or_rejection_contract",
                    "concrete_regression": "specific_counterexample",
                }.get(strategy, "behavioral_oracle"),
            }
        )
    return specs


def _format_retry_feedback(feedback: dict[str, Any] | None) -> str:
    if not feedback:
        return ""
    return (
        "\n=== Previous strengthening attempt feedback ===\n"
        f"attempt: {feedback.get('attempt')}\n"
        f"matrix_counts: {json.dumps(feedback.get('counts') or {}, ensure_ascii=False)}\n"
        f"strategy_summary_verdict: {feedback.get('strategy_summary_verdict')}\n"
        f"pbt_status: {feedback.get('pbt_status')}\n"
        f"failure_summary: {feedback.get('failure_summary') or ''}\n"
        f"per_survivor_verdicts: {json.dumps(feedback.get('per_survivor_verdicts') or {}, ensure_ascii=False)}\n"
        f"previous_extra_test_patch_excerpt:\n{feedback.get('extra_test_patch_excerpt') or ''}\n\n"
        "Revise the test harness. If the previous attempt survived, strengthen the oracle and target the listed survivors. "
        "If golden failed or errored, simplify/fix the harness so it passes golden before targeting candidates.\n"
    )


def _strategy_issue_description(
    instance: dict[str, Any],
    survivors: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    gap: dict[str, Any],
    strategy: str,
    *,
    target_survivor_ids: list[str] | None = None,
    attempt: int = 1,
    feedback: dict[str, Any] | None = None,
) -> str:
    original = str(instance.get("issue_description") or instance.get("problem_statement") or "")
    survivor_summary = [
        {
            "survivor_id": _survivor_id(s, i),
            "source": s.get("source"),
            "description": s.get("description"),
        }
        for i, s in enumerate(survivors)
    ]
    validation_targets = [
        {
            "candidate_id": c.get("name"),
            "source": c.get("source"),
            "candidate_kind": c.get("candidate_kind"),
            "description": c.get("description"),
        }
        for c in candidates
    ]
    target_survivor_ids = target_survivor_ids or [str(c.get("name")) for c in candidates if c.get("candidate_kind") == "survived_mutant"]
    target_set = set(target_survivor_ids)
    counterexample_targets = [s for s in survivor_summary if str(s.get("survivor_id")) in target_set]
    return (
        f"{original}\n\n"
        "=== BRATA behavior-gap strengthening target ===\n"
        "The survived mutants are counterexample evidence for missing tests. "
        "Your primary objective is counterexample-guided test augmentation: gold patch must pass, "
        "and the listed target survivor must fail. The selected strategy constrains how to generalize "
        "that counterexample into a behavior-level test rather than a patch-specific assertion.\n\n"
        f"behavior_gap_id: {gap.get('behavior_gap_id')}\n"
        f"summary: {gap.get('summary')}\n"
        f"behavior_gaps: {json.dumps(gap.get('behavior_gaps') or [], ensure_ascii=False)}\n"
        f"oracle_specs: {json.dumps(_oracle_specs(gap, strategy, target_survivor_ids), ensure_ascii=False)}\n"
        f"mutant_trigger_requirements: {json.dumps(gap.get('mutant_trigger_requirements') or [], ensure_ascii=False)}\n"
        f"mutant_patch_excerpts: {json.dumps(gap.get('mutant_patch_excerpts') or {}, ensure_ascii=False)}\n"
        f"evidence_survivors: {json.dumps(survivor_summary, ensure_ascii=False)}\n"
        f"counterexample_target_survivor_ids: {json.dumps(target_survivor_ids, ensure_ascii=False)}\n"
        f"counterexample_targets: {json.dumps(counterexample_targets, ensure_ascii=False)}\n"
        f"validation_targets: {json.dumps(validation_targets, ensure_ascii=False)}\n"
        f"why_original_suite_missed_it: {gap.get('why_original_suite_missed_it')}\n"
        f"anti_overfit_rules: {json.dumps(gap.get('anti_overfit_rules') or [], ensure_ascii=False)}\n\n"
        f"selected_strategy: {strategy}\n"
        f"attempt: {attempt}\n"
        f"strategy_guidance: {STRATEGY_GUIDANCE[strategy]}\n\n"
        "Your generated PBT/adversarial harness must pass on the golden patch and should kill the target survivor. "
        "Use the target survivor as the concrete differentiating example, then apply the selected strategy to avoid overfitting. "
        "Killing additional survived mutants or held-out plausible patches is useful, but do not weaken the target oracle to chase breadth.\n"
        "Before writing tests, identify the concrete API/function under test, the observable, and the oracle. "
        "Assertions must check the observable behavior directly, not just execute inputs.\n"
        "For every validation_target, include at least one named case or case family intended to exercise its changed_surface. "
        "The harness is weak if it only checks broad equivalence but never drives the changed branch/condition. "
        "If a target appears equivalent after reasoning, still include the closest differentiating probe and make the oracle explicit.\n"
        f"{_format_retry_feedback(feedback)}"
    )


def _make_strategy_instance(
    *,
    instance: dict[str, Any],
    survivors: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    gap: dict[str, Any],
    strategy: str,
    target_survivor_ids: list[str] | None = None,
    attempt: int = 1,
    feedback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(instance)
    target_survivor_ids = target_survivor_ids or [_survivor_id(s, i) for i, s in enumerate(survivors)]
    out["issue_description"] = _strategy_issue_description(
        instance,
        survivors,
        candidates,
        gap,
        strategy,
        target_survivor_ids=target_survivor_ids,
        attempt=attempt,
        feedback=feedback,
    )
    out["problem_statement"] = out["issue_description"]
    out.pop("candidate_patch_path", None)
    out["candidate_patches"] = candidates
    out["behavior_gap"] = gap
    out["behavior_strategy"] = strategy
    out["behavior_oracle_specs"] = _oracle_specs(gap, strategy, target_survivor_ids)
    out["strengthening_attempt"] = attempt
    out["survivor_ids"] = [_survivor_id(s, i) for i, s in enumerate(survivors)]
    out["target_survivor_ids"] = target_survivor_ids
    out["validation_candidate_ids"] = [c["name"] for c in candidates]
    # Avoid accidentally validating against dataset model patches instead of this survivor.
    for key in ("gpt5_repair_success", "qwen3_repair_success"):
        out[key] = False
    for key in ("gpt5_patch", "qwen3_patch", "candidate_patch", "gpt5_patch_path"):
        out[key] = ""
    return out


def _run_pbt(
    instance_path: Path,
    output_dir: Path,
    *,
    timeout: int,
    extra_test_patch: Path | None = None,
    repair_rounds: int = 0,
    use_fix_run: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timeout = max(1, int(timeout))
    cmd = [
        sys.executable,
        "-m",
        "src.pbt_agent.run_instance",
        "--instance-json",
        str(instance_path),
        "--output-dir",
        str(output_dir),
        "--project-root",
        str(ROOT),
    ]
    if extra_test_patch is not None:
        cmd += ["--extra-test-patch", str(extra_test_patch)]
    if repair_rounds > 0 and extra_test_patch is None:
        cmd += ["--repair-rounds", str(repair_rounds)]
    env = os.environ.copy()
    # Keep internal per-stage limits aligned with the CLI timeout, but let the
    # outer wrapper wait longer so run_instance can persist its final artifacts.
    env["BRATA_PBT_MAX_BUILD_TIME"] = str(timeout)
    env["BRATA_PBT_MAX_EXECUTE_PBT_TIME"] = str(timeout)
    env["BRATA_PBT_MAX_DIFFERENTIAL_TIME"] = str(timeout)
    if use_fix_run:
        env["BRATA_USE_FIX_RUN"] = "1"
    outer_timeout = timeout + max(120, min(900, timeout // 3))
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=False,
            timeout=outer_timeout,
        )
        exit_code = proc.returncode
        stdout_bytes = proc.stdout or b""
        stderr_bytes = proc.stderr or b""
    except subprocess.TimeoutExpired as exc:
        exit_code = 124
        stdout_bytes = exc.stdout or b""
        stderr_bytes = (exc.stderr or b"") + b"\n[outer_timeout]\n"
    elapsed_sec = time.monotonic() - t0
    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    (output_dir / "run_instance_stdout.txt").write_text(stdout, encoding="utf-8")
    (output_dir / "run_instance_stderr.txt").write_text(stderr, encoding="utf-8")
    result_path = output_dir / "pbt_result.json"
    result: dict[str, Any] = {}
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = {}
    _export_track_logs(output_dir, result)
    primary_stdout, primary_stderr = _primary_track_log_text(result, stdout, stderr)
    (output_dir / "stdout.txt").write_text(primary_stdout, encoding="utf-8")
    (output_dir / "stderr.txt").write_text(primary_stderr, encoding="utf-8")
    return {
        "exit_code": exit_code,
        "runtime_sec": round(elapsed_sec, 3),
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
        "pbt_result": result,
    }


def _load_attempt_generation_plan(attempt_dir: Path) -> dict[str, Any] | None:
    result_path = attempt_dir / "pbt_result.json"
    if not result_path.exists():
        return None
    try:
        result = json.loads(result_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    plan = result.get("generation_plan")
    return plan if isinstance(plan, dict) and plan else None


def _load_completed_strategy_rows(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, list) and all(isinstance(row, dict) for row in data):
        return data
    if isinstance(data, dict):
        return [data]
    return None


def _track_log_text(track: dict[str, Any]) -> tuple[str, str]:
    stdout = str(track.get("stdout") or track.get("stdout_tail") or "")
    stderr = str(track.get("stderr") or track.get("stderr_tail") or "")
    return stdout, stderr


def _export_track_logs(output_dir: Path, result: dict[str, Any]) -> None:
    golden = result.get("golden_track_result") or {}
    g_out, g_err = _track_log_text(golden)
    if g_out or g_err:
        (output_dir / "golden_stdout.txt").write_text(g_out, encoding="utf-8")
        (output_dir / "golden_stderr.txt").write_text(g_err, encoding="utf-8")

    first = result.get("candidate_track_result") or {}
    c_out, c_err = _track_log_text(first)
    if c_out or c_err:
        (output_dir / "candidate_stdout.txt").write_text(c_out, encoding="utf-8")
        (output_dir / "candidate_stderr.txt").write_text(c_err, encoding="utf-8")

    all_candidates = result.get("candidate_track_results") or {}
    if isinstance(all_candidates, dict):
        for name, track in all_candidates.items():
            if not isinstance(track, dict):
                continue
            out, err = _track_log_text(track)
            safe = _safe(str(name))
            if out or err:
                (output_dir / f"candidate_{safe}_stdout.txt").write_text(out, encoding="utf-8")
                (output_dir / f"candidate_{safe}_stderr.txt").write_text(err, encoding="utf-8")


def _primary_track_log_text(result: dict[str, Any], fallback_stdout: str, fallback_stderr: str) -> tuple[str, str]:
    golden = result.get("golden_track_result") or {}
    if golden:
        out, err = _track_log_text(golden)
        return out or fallback_stdout, err or fallback_stderr
    candidate = result.get("candidate_track_result") or {}
    if candidate:
        out, err = _track_log_text(candidate)
        return out or fallback_stdout, err or fallback_stderr
    return fallback_stdout, fallback_stderr


def _matrix_verdict(run: dict[str, Any]) -> str:
    if run.get("exit_code") not in (0, 1):
        return "error"
    result = run.get("pbt_result") or {}
    diff = result.get("differential_verdict") or {}
    verdict = diff.get("verdict")
    if not diff and run.get("exit_code") not in (0, None):
        return "error"
    if verdict == "fail":
        per_patch = diff.get("per_patch") or {}
        if per_patch:
            patch_verdicts = [v.get("verdict") for v in per_patch.values() if isinstance(v, dict)]
            meaningful_fail = any(
                isinstance(v, dict)
                and v.get("verdict") == "fail"
                and (int(v.get("n_mismatch") or 0) > 0 or int(v.get("n_missing") or 0) > 0)
                for v in per_patch.values()
            )
            if meaningful_fail:
                return "killed"
            if patch_verdicts and all(v == "vacuous" for v in patch_verdicts):
                return "vacuous"
            if patch_verdicts and all(v in {"vacuous", "error", "skipped"} for v in patch_verdicts):
                return "error"
        return "killed"
    if verdict == "pass":
        return "survived"
    if verdict == "skipped":
        return "skipped"
    if verdict == "vacuous":
        return "vacuous"
    if verdict == "error":
        return "error"
    return "unknown"


def _count_verdicts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("matrix_verdict"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _should_retry(rows: list[dict[str, Any]]) -> bool:
    counts = _count_verdicts(rows)
    if not rows or counts.get("dry_run", 0):
        return False
    return counts.get("killed", 0) < len(rows)


def _attempt_score(rows: list[dict[str, Any]]) -> tuple[int, int, int, int, int]:
    counts = _count_verdicts(rows)
    valid = counts.get("killed", 0) + counts.get("survived", 0)
    return (
        counts.get("killed", 0),
        valid,
        -counts.get("error", 0),
        -counts.get("vacuous", 0),
        -counts.get("unknown", 0),
    )


def _single_patch_verdict(diff: dict[str, Any] | None, run: dict[str, Any]) -> str:
    if not diff:
        return "error" if run.get("exit_code") not in (0, None) else "unknown"
    verdict = diff.get("verdict")
    if verdict == "fail":
        if int(diff.get("n_mismatch") or 0) > 0 or int(diff.get("n_missing") or 0) > 0:
            return "killed"
        return "vacuous"
    if verdict == "pass":
        return "survived"
    if verdict in {"skipped", "vacuous", "error"}:
        return str(verdict)
    return "unknown"


def _failure_summary(run: dict[str, Any]) -> str:
    result = run.get("pbt_result") or {}
    diff = result.get("differential_verdict") or {}
    reason = diff.get("reason") or result.get("failure_reason") or ""
    if reason:
        return str(reason)[:500]
    stderr = str(run.get("stderr_tail") or "").strip()
    return stderr[-500:]


def _row_failure_summary(run: dict[str, Any], patch_diff: Any) -> str:
    if isinstance(patch_diff, dict):
        reason = patch_diff.get("reason")
        if reason:
            return str(reason)[:500]
    return _failure_summary(run)


def _extra_test_excerpt(output_dir: Path) -> str:
    p = output_dir / "extra_test.patch"
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")[:6000]


def _feedback_from_attempt(
    *,
    attempt: int,
    rows: list[dict[str, Any]],
    run: dict[str, Any],
    output_dir: Path,
    strategy_summary_verdict: str,
) -> dict[str, Any]:
    result = run.get("pbt_result") or {}
    return {
        "attempt": attempt,
        "counts": _count_verdicts(rows),
        "strategy_summary_verdict": strategy_summary_verdict,
        "pbt_status": result.get("status"),
        "failure_summary": _failure_summary(run),
        "per_survivor_verdicts": {
            str(row.get("survivor_id")): {
                "matrix_verdict": row.get("matrix_verdict"),
                "differential_verdict": row.get("differential_verdict"),
                "failure_summary": row.get("failure_summary"),
            }
            for row in rows
        },
        "extra_test_patch_excerpt": _extra_test_excerpt(output_dir),
    }


def _rows_for_run(
    *,
    iid: str,
    candidates: list[dict[str, Any]],
    strategy: str,
    gap: dict[str, Any],
    run: dict[str, Any],
    output_dir: Path,
    attempt: int,
    strategy_summary_verdict: str,
    dry_run: bool,
    eval_split: str = "train",
    target_survivor_id: str = "",
) -> list[dict[str, Any]]:
    result = run.get("pbt_result") or {}
    exec_summary = result.get("execution_summary") or result.get("pbt_execution_summary") or {}
    token_usage = exec_summary.get("llm_token_usage") if isinstance(exec_summary, dict) else None
    diff = result.get("differential_verdict") or {}
    per_patch = diff.get("per_patch") or {}
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        cid = str(candidate.get("name") or "")
        patch_diff = per_patch.get(cid)
        survivor_verdict = "dry_run" if dry_run else _single_patch_verdict(patch_diff, run)
        rows.append(
            {
                "instance_id": iid,
                "target_survivor_id": target_survivor_id,
                "survivor_id": cid,
                "survivor_source": candidate.get("source"),
                "candidate_kind": candidate.get("candidate_kind"),
                "eval_split": eval_split,
                "strategy": strategy,
                "behavior_gap_id": gap.get("behavior_gap_id"),
                "matrix_verdict": survivor_verdict,
                "strategy_summary_verdict": strategy_summary_verdict,
                "attempt": attempt,
                "pbt_exit_code": run.get("exit_code"),
                "runtime_sec": run.get("runtime_sec") or result.get("runtime_sec"),
                "llm_input_tokens": (token_usage or {}).get("input_tokens", 0) if isinstance(token_usage, dict) else 0,
                "llm_output_tokens": (token_usage or {}).get("output_tokens", 0) if isinstance(token_usage, dict) else 0,
                "llm_total_tokens": (token_usage or {}).get("total_tokens", 0) if isinstance(token_usage, dict) else 0,
                "behavior_gap_llm_runtime_sec": gap.get("behavior_gap_llm_runtime_sec", 0),
                "behavior_gap_llm_total_tokens": (gap.get("behavior_gap_llm_token_usage") or {}).get("total_tokens", 0)
                if isinstance(gap.get("behavior_gap_llm_token_usage"), dict) else 0,
                "output_dir": _rel(output_dir),
                "extra_test_patch_path": _rel(output_dir / "extra_test.patch") if (output_dir / "extra_test.patch").exists() else "",
                "differential_verdict": patch_diff,
                "pbt_status": result.get("status"),
                "failure_summary": _row_failure_summary(run, patch_diff)
                if survivor_verdict in {"error", "unknown", "vacuous", "skipped"} else "",
            }
        )
    return rows


def _build_group_context(
    *,
    index: int,
    iid: str,
    group: list[dict[str, Any]],
    instance: dict[str, Any],
    out_dir: Path,
    model_patch_sources: list[str],
    targeting_mode: str,
    resume: bool,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]], list[tuple[str, list[dict[str, Any]]]]]:
    root = out_dir / _safe(iid)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[{index}] {iid} survivors={len(group)}", flush=True)

    mutant_patches: dict[str, str] = {}
    for i, survivor in enumerate(group):
        sid = _survivor_id(survivor, i)
        mutant_patches[sid] = _read_patch(str(survivor["candidate_patch_path"]))
        (root / f"survived_mutant__{sid}.patch").write_text(mutant_patches[sid], encoding="utf-8")

    gap_path = root / "behavior_gap.json"
    gap: dict[str, Any] | None = None
    if resume and gap_path.exists():
        try:
            loaded = json.loads(gap_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                gap = loaded
        except (OSError, json.JSONDecodeError):
            gap = None
    if gap is None:
        gap = _generate_behavior_gap(instance, group, mutant_patches)
        gap["survivors"] = group
        gap_path.write_text(json.dumps(gap, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        gap.setdefault("survivors", group)

    test_candidates = _model_patch_candidates(instance, model_patch_sources)

    if targeting_mode == "grouped":
        targets = [("group", group)]
    else:
        targets = []
        for i, survivor in enumerate(group):
            sid = _survivor_id(survivor, i)
            target_survivor = dict(survivor)
            target_survivor["id"] = sid
            targets.append((sid, [target_survivor]))
    return root, gap, test_candidates, targets


def _process_target_strategy(
    *,
    index: int,
    iid: str,
    group: list[dict[str, Any]],
    instance: dict[str, Any],
    root: Path,
    gap: dict[str, Any],
    test_candidates: list[dict[str, Any]],
    target_sid: str,
    target_survivors: list[dict[str, Any]],
    strategy: str,
    pbt_timeout: int,
    repair_rounds: int,
    dry_run: bool,
    targeting_mode: str,
    resume: bool,
    use_fix_run: bool,
) -> list[dict[str, Any]]:
    train_candidates = _candidate_specs(instance=instance, survivors=target_survivors, model_patch_sources=[])
    target_ids = [str(c.get("name")) for c in train_candidates if c.get("candidate_kind") == "survived_mutant"]
    target_root = root if targeting_mode == "grouped" else root / _safe(target_sid)
    sdir = target_root / strategy
    sdir.mkdir(parents=True, exist_ok=True)
    if resume:
        cached_rows = _load_completed_strategy_rows(sdir / "strategy_result.json")
        if cached_rows is not None:
            print(
                f"  [{index}] target={target_sid} strategy={strategy} resume rows={len(cached_rows)}",
                flush=True,
            )
            return cached_rows

    feedback: dict[str, Any] | None = None
    strategy_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    best_attempt_dir: Path | None = None
    attempts = 1
    for attempt in range(1, attempts + 1):
        attempt_dir = sdir if attempts == 1 else sdir / f"attempt_{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        target = _make_strategy_instance(
            instance=instance,
            survivors=group,
            candidates=train_candidates,
            gap=gap,
            strategy=strategy,
            target_survivor_ids=target_ids,
            attempt=attempt,
            feedback=feedback,
        )
        inst_path = attempt_dir / "instance.json"
        inst_path.write_text(json.dumps(target, indent=2, ensure_ascii=False), encoding="utf-8")
        if dry_run:
            run = {"exit_code": None, "pbt_result": {}, "dry_run": True}
            verdict = "dry_run"
        else:
            print(f"  [{index}] target={target_sid} strategy={strategy} attempt={attempt}", flush=True)
            try:
                run = _run_pbt(
                    inst_path,
                    attempt_dir,
                    timeout=pbt_timeout,
                    repair_rounds=repair_rounds,
                    use_fix_run=use_fix_run,
                )
                verdict = _matrix_verdict(run)
            except subprocess.TimeoutExpired:
                run = {"exit_code": 124, "pbt_result": {}, "stderr_tail": "[timeout]"}
                verdict = "error"
        strategy_rows = _rows_for_run(
            iid=iid,
            candidates=train_candidates,
            strategy=strategy,
            gap=gap,
            run=run,
            output_dir=attempt_dir,
            attempt=attempt,
            strategy_summary_verdict=verdict,
            dry_run=dry_run,
            eval_split="train",
            target_survivor_id=target_sid,
        )
        (attempt_dir / "strategy_result.json").write_text(json.dumps(strategy_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        counts = _count_verdicts(strategy_rows)
        print(f"    [{index}] target={target_sid} attempt={attempt} -> {json.dumps(counts, ensure_ascii=False)}", flush=True)
        if not best_rows or _attempt_score(strategy_rows) > _attempt_score(best_rows):
            best_rows = strategy_rows
            best_attempt_dir = attempt_dir
        if not _should_retry(strategy_rows) or attempt == attempts:
            break
        feedback = _feedback_from_attempt(
            attempt=attempt,
            rows=strategy_rows,
            run=run,
            output_dir=attempt_dir,
            strategy_summary_verdict=verdict,
        )

    final_rows = best_rows or strategy_rows
    train_killed = any(row.get("matrix_verdict") == "killed" for row in final_rows)
    for row in final_rows:
        row["model_eval_policy"] = "run_if_train_killed"
        if test_candidates and not train_killed:
            row["model_eval_skipped_reason"] = "train_not_killed"
    if test_candidates and train_killed and best_attempt_dir is not None and not dry_run:
        best_patch = best_attempt_dir / "extra_test.patch"
        if best_patch.exists() and best_patch.stat().st_size > 0:
            eval_dir = sdir / "model_eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            eval_target = _make_strategy_instance(
                instance=instance,
                survivors=group,
                candidates=test_candidates,
                gap=gap,
                strategy=strategy,
                target_survivor_ids=target_ids,
                attempt=int(final_rows[0].get("attempt") or 1) if final_rows else 1,
                feedback=None,
            )
            best_plan = _load_attempt_generation_plan(best_attempt_dir)
            if best_plan:
                eval_target["generation_plan"] = best_plan
            eval_inst_path = eval_dir / "instance.json"
            eval_inst_path.write_text(json.dumps(eval_target, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                eval_run = _run_pbt(
                    eval_inst_path,
                    eval_dir,
                    timeout=pbt_timeout,
                    extra_test_patch=best_patch,
                    use_fix_run=use_fix_run,
                )
                eval_verdict = _matrix_verdict(eval_run)
            except subprocess.TimeoutExpired:
                eval_run = {"exit_code": 124, "pbt_result": {}, "stderr_tail": "[timeout]"}
                eval_verdict = "error"
            model_rows = _rows_for_run(
                iid=iid,
                candidates=test_candidates,
                strategy=strategy,
                gap=gap,
                run=eval_run,
                output_dir=eval_dir,
                attempt=int(final_rows[0].get("attempt") or 1) if final_rows else 1,
                strategy_summary_verdict=eval_verdict,
                dry_run=False,
                eval_split="test",
                target_survivor_id=target_sid,
            )
            (eval_dir / "strategy_result.json").write_text(json.dumps(model_rows, indent=2, ensure_ascii=False), encoding="utf-8")
            final_rows = final_rows + model_rows
    (sdir / "strategy_result.json").write_text(json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_rows


def _process_instance_group(
    *,
    index: int,
    iid: str,
    group: list[dict[str, Any]],
    instance: dict[str, Any],
    strategies: list[str],
    out_dir: Path,
    pbt_timeout: int,
    repair_rounds: int,
    model_patch_sources: list[str],
    dry_run: bool,
    targeting_mode: str,
    resume: bool,
    use_fix_run: bool,
) -> tuple[int, list[dict[str, Any]]]:
    root, gap, test_candidates, targets = _build_group_context(
        index=index,
        iid=iid,
        group=group,
        instance=instance,
        out_dir=out_dir,
        model_patch_sources=model_patch_sources,
        targeting_mode=targeting_mode,
        resume=resume,
    )
    rows: list[dict[str, Any]] = []
    for target_sid, target_survivors in targets:
        for strategy in strategies:
            rows.extend(
                _process_target_strategy(
                    index=index,
                    iid=iid,
                    group=group,
                    instance=instance,
                    root=root,
                    gap=gap,
                    test_candidates=test_candidates,
                    target_sid=target_sid,
                    target_survivors=target_survivors,
                    strategy=strategy,
                    pbt_timeout=pbt_timeout,
                    repair_rounds=repair_rounds,
                    dry_run=dry_run,
                    targeting_mode=targeting_mode,
                    resume=resume,
                    use_fix_run=use_fix_run,
                )
            )
    return len(group), rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--survivors", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "behavior_gap_strengthening")
    ap.add_argument("--instances", nargs="*", default=[], help="Optional instance_id allowlist.")
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N selected survivor instance groups before applying --limit.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Limit number of instance_id groups to strengthen.")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--pbt-timeout", type=int, default=7200)
    ap.add_argument("--jobs", type=int, default=1, help="Parallel workers.")
    ap.add_argument(
        "--parallel-granularity",
        choices=["strategy", "instance"],
        default="strategy",
        help="Parallelize by target/strategy rows or by instance_id groups.",
    )
    ap.add_argument("--docker-network", default="", help="Docker network mode for PBT containers, e.g. host.")
    ap.add_argument(
        "--use-fix-run",
        action="store_true",
        help="Use /home/fix.patch + /home/test.patch + /home/fix_run.sh semantics in PBT golden/candidate tracks and differential eval.",
    )
    ap.add_argument("--http-proxy", default="", help="HTTP proxy to pass into Docker containers and git config.")
    ap.add_argument("--https-proxy", default="", help="HTTPS proxy to pass into Docker containers and git config.")
    ap.add_argument("--no-proxy", default="", help="NO_PROXY value to pass into Docker containers.")
    ap.add_argument(
        "--repair-rounds",
        type=int,
        default=1,
        help="Internal same-Agent-context repair rounds per target x strategy after differential feedback.",
    )
    ap.add_argument(
        "--targeting-mode",
        choices=["per-survivor", "grouped"],
        default="per-survivor",
        help="per-survivor targets one survived mutant at a time; grouped preserves the old all-survivors-at-once behavior.",
    )
    ap.add_argument(
        "--model-patch-sources",
        default="gpt5,qwen3",
        help="Comma-separated dataset model patch sources to evaluate as held-out test candidates, e.g. gpt5,qwen3. Empty disables.",
    )
    ap.add_argument(
        "--source-limits",
        default="",
        help=(
            "Comma-separated survivor source limits per instance group, e.g. rules=3,external=2. "
            "Unlisted sources are unlimited. LLM-generated mutations are usually source=external."
        ),
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-strategy strategy_result.json files and run only missing target/strategy work.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Create targets and behavior_gap.json, but do not run PBT.")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    if args.docker_network:
        os.environ["BRATA_DOCKER_NETWORK"] = args.docker_network
    if args.http_proxy:
        os.environ["BRATA_DOCKER_HTTP_PROXY"] = args.http_proxy
    if args.https_proxy:
        os.environ["BRATA_DOCKER_HTTPS_PROXY"] = args.https_proxy
    if args.no_proxy:
        os.environ["BRATA_DOCKER_NO_PROXY"] = args.no_proxy

    dataset = _load_dataset_index(args.input)
    survivors = _load_survivors(args.survivors)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    model_patch_sources = [s.strip() for s in args.model_patch_sources.split(",") if s.strip()]
    try:
        source_limits = _parse_source_limits(args.source_limits)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    unknown = [s for s in strategies if s not in STRATEGIES]
    if unknown:
        print(f"ERROR: unknown strategies: {unknown}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wall_t0 = time.monotonic()
    matrix_rows: list[dict[str, Any]] = []
    processed_survivors = 0
    groups = _group_survivors(survivors)
    allow_instances = set(args.instances or [])
    tasks: list[tuple[int, str, list[dict[str, Any]], dict[str, Any]]] = []
    skipped_by_offset = 0
    for iid, group in groups:
        if allow_instances and iid not in allow_instances:
            continue
        if iid not in dataset:
            print(f"skip {iid}: missing dataset row", flush=True)
            continue
        group = [s for s in group if s.get("candidate_patch_path")]
        if not group:
            print(f"skip {iid}: no survivors with candidate_patch_path", flush=True)
            continue
        original_group_len = len(group)
        group = _apply_source_limits(group, source_limits)
        if not group:
            print(f"skip {iid}: all survivors removed by source limits {source_limits}", flush=True)
            continue
        if source_limits and len(group) != original_group_len:
            print(f"limit {iid}: survivors {original_group_len} -> {len(group)} by source_limits={source_limits}", flush=True)
        if args.offset and skipped_by_offset < args.offset:
            skipped_by_offset += 1
            continue
        tasks.append((len(tasks) + 1, iid, group, dataset[iid]))
        if args.limit and len(tasks) >= args.limit:
            break

    if args.jobs <= 1 or args.parallel_granularity == "instance":
        for index, iid, group, instance in tasks:
            n_survivors, rows = _process_instance_group(
                index=index,
                iid=iid,
                group=group,
                instance=instance,
                strategies=strategies,
                out_dir=args.out_dir,
                pbt_timeout=args.pbt_timeout,
                repair_rounds=args.repair_rounds,
                model_patch_sources=model_patch_sources,
                dry_run=args.dry_run,
                targeting_mode=args.targeting_mode,
                resume=args.resume,
                use_fix_run=args.use_fix_run,
            )
            processed_survivors += n_survivors
            matrix_rows.extend(rows)
    else:
        strategy_tasks: list[dict[str, Any]] = []
        for index, iid, group, instance in tasks:
            root, gap, test_candidates, targets = _build_group_context(
                index=index,
                iid=iid,
                group=group,
                instance=instance,
                out_dir=args.out_dir,
                model_patch_sources=model_patch_sources,
                targeting_mode=args.targeting_mode,
                resume=args.resume,
            )
            processed_survivors += len(group)
            for target_sid, target_survivors in targets:
                for strategy in strategies:
                    strategy_tasks.append(
                        {
                            "index": index,
                            "iid": iid,
                            "group": group,
                            "instance": instance,
                            "root": root,
                            "gap": gap,
                            "test_candidates": test_candidates,
                            "target_sid": target_sid,
                            "target_survivors": target_survivors,
                            "strategy": strategy,
                            "pbt_timeout": args.pbt_timeout,
                            "repair_rounds": args.repair_rounds,
                            "dry_run": args.dry_run,
                            "targeting_mode": args.targeting_mode,
                            "resume": args.resume,
                            "use_fix_run": args.use_fix_run,
                        }
                    )
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(_process_target_strategy, **task) for task in strategy_tasks]
            for fut in as_completed(futures):
                matrix_rows.extend(fut.result())

    selected_strategy_by_target: dict[str, str] = {}
    train_scores: dict[tuple[str, str, str], dict[str, int]] = {}
    for row in matrix_rows:
        if row.get("eval_split") != "train":
            continue
        iid = str(row.get("instance_id") or "")
        target_sid = str(row.get("target_survivor_id") or "group")
        strategy = str(row.get("strategy") or "")
        verdict = str(row.get("matrix_verdict") or "")
        if not iid or not strategy:
            continue
        key = (iid, target_sid, strategy)
        train_scores.setdefault(key, {})
        train_scores[key][verdict] = train_scores[key].get(verdict, 0) + 1
    for (iid, target_sid, strategy), verdicts in train_scores.items():
        valid = verdicts.get("killed", 0) + verdicts.get("survived", 0)
        score = (
            verdicts.get("killed", 0),
            valid,
            -verdicts.get("error", 0),
            -verdicts.get("vacuous", 0),
            -verdicts.get("unknown", 0),
            -verdicts.get("skipped", 0),
        )
        selector_key = f"{iid}::{target_sid}"
        current = selected_strategy_by_target.get(selector_key)
        if current is None:
            selected_strategy_by_target[selector_key] = strategy
            continue
        current_score = train_scores.get((iid, target_sid, current), {})
        current_valid = current_score.get("killed", 0) + current_score.get("survived", 0)
        current_tuple = (
            current_score.get("killed", 0),
            current_valid,
            -current_score.get("error", 0),
            -current_score.get("vacuous", 0),
            -current_score.get("unknown", 0),
            -current_score.get("skipped", 0),
        )
        if score > current_tuple:
            selected_strategy_by_target[selector_key] = strategy
    for row in matrix_rows:
        selector_key = f"{row.get('instance_id') or ''}::{row.get('target_survivor_id') or 'group'}"
        row["selected_by_train"] = row.get("strategy") == selected_strategy_by_target.get(selector_key)

    counts: dict[str, int] = {}
    for row in matrix_rows:
        counts[str(row.get("matrix_verdict"))] = counts.get(str(row.get("matrix_verdict")), 0) + 1
    split_counts: dict[str, dict[str, int]] = {}
    split_kind_counts: dict[str, dict[str, int]] = {}
    split_strategy_counts: dict[str, dict[str, dict[str, int]]] = {}
    selected_split_counts: dict[str, dict[str, int]] = {}
    total_runtime_sec = 0.0
    total_llm_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for row in matrix_rows:
        total_runtime_sec = round(total_runtime_sec + float(row.get("runtime_sec") or 0), 3)
        total_llm_tokens["input_tokens"] += int(row.get("llm_input_tokens") or 0)
        total_llm_tokens["output_tokens"] += int(row.get("llm_output_tokens") or 0)
        total_llm_tokens["total_tokens"] += int(row.get("llm_total_tokens") or 0)
        split = str(row.get("eval_split") or "unknown")
        split_counts.setdefault(split, {})
        verdict = str(row.get("matrix_verdict"))
        split_counts[split][verdict] = split_counts[split].get(verdict, 0) + 1
        kind = str(row.get("candidate_kind") or "unknown")
        split_kind_counts.setdefault(split, {})
        split_kind_counts[split][kind] = split_kind_counts[split].get(kind, 0) + 1
        strategy = str(row.get("strategy") or "unknown")
        split_strategy_counts.setdefault(split, {}).setdefault(strategy, {})
        split_strategy_counts[split][strategy][verdict] = split_strategy_counts[split][strategy].get(verdict, 0) + 1
        if row.get("selected_by_train") is True:
            selected_split_counts.setdefault(split, {})
            selected_split_counts[split][verdict] = selected_split_counts[split].get(verdict, 0) + 1
    summary = {
        "processed_instances": len(tasks),
        "processed_survivors": processed_survivors,
        "offset": args.offset,
        "skipped_by_offset": skipped_by_offset,
        "jobs": args.jobs,
        "parallel_granularity": args.parallel_granularity,
        "repair_rounds": args.repair_rounds,
        "targeting_mode": args.targeting_mode,
        "model_patch_sources": model_patch_sources,
        "source_limits": source_limits,
        "matrix_counts": counts,
        "split_matrix_counts": split_counts,
        "split_candidate_kind_counts": split_kind_counts,
        "split_strategy_counts": split_strategy_counts,
        "selected_strategy_by_target": selected_strategy_by_target,
        "selected_by_train_split_counts": selected_split_counts,
        "row_runtime_sec_sum": total_runtime_sec,
        "row_llm_token_usage_sum": total_llm_tokens,
        "wall_runtime_sec": round(time.monotonic() - wall_t0, 3),
        "out_dir": str(args.out_dir),
    }

    matrix = {
        "n_instances_processed": len(tasks),
        "n_survivors_processed": processed_survivors,
        "offset": args.offset,
        "skipped_by_offset": skipped_by_offset,
        "jobs": args.jobs,
        "parallel_granularity": args.parallel_granularity,
        "repair_rounds": args.repair_rounds,
        "targeting_mode": args.targeting_mode,
        "model_patch_sources": model_patch_sources,
        "source_limits": source_limits,
        "strategies": strategies,
        "summary": summary,
        "rows": matrix_rows,
    }
    (args.out_dir / "matrix.json").write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "matrix.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in matrix_rows),
        encoding="utf-8",
    )
    with (args.out_dir / "matrix.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "instance_id",
            "target_survivor_id",
            "survivor_id",
            "survivor_source",
            "candidate_kind",
            "eval_split",
            "strategy",
            "behavior_gap_id",
            "matrix_verdict",
            "strategy_summary_verdict",
            "selected_by_train",
            "attempt",
            "pbt_exit_code",
            "runtime_sec",
            "llm_input_tokens",
            "llm_output_tokens",
            "llm_total_tokens",
            "behavior_gap_llm_runtime_sec",
            "behavior_gap_llm_total_tokens",
            "pbt_status",
            "failure_summary",
            "output_dir",
            "extra_test_patch_path",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in matrix_rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
