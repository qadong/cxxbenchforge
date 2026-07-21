"""LangChain tools for single_pbt_agent: explore, plan, edit harness, validate in Docker."""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Literal

from langchain_core.tools import tool

from ..utils import build_file_outline_from_lines, estimate_text_tokens, format_lines_with_line_numbers
from .context import PbtToolContext
from .corpus_models import BRATA_CORPUS_REL, BRATA_RESULTS_REL
from .deps_bootstrap import initial_build_sh_header, merge_build_sh
from .docker_stages import (
    docker_cat_repo_file,
    docker_list_repo_dir,
    find_rule_based_mutations,
    run_docker_mutation_check,
    run_docker_stage,
    validate_harness_command_snippet,
    validate_build_snippet,
)
from .llm_client import get_pbt_llm
from .mutation_llm import invoke_llm_mutation_variants
from .file_edit import apply_insert, apply_replace, join_lines, normalize_repo_rel_path, split_lines
from .patch_synthesis import rebuild_extra_test_patch
from .properties import validate_generation_plan


_CASE_RESULTS_SAMPLE_BEGIN = "BRATA_CASE_RESULTS_SAMPLE_BEGIN"
_CASE_RESULTS_SAMPLE_END = "BRATA_CASE_RESULTS_SAMPLE_END"
_CASE_RESULTS_LINE_COUNT = "BRATA_CASE_RESULTS_LINE_COUNT="


def _truncate_observation_value(value: Any, *, limit: int = 700) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"... [truncated {len(value)} chars]"
    if isinstance(value, dict):
        return {str(k): _truncate_observation_value(v, limit=limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate_observation_value(v, limit=limit) for v in value[:20]]
    return value


def _summarize_case_results_from_stdout(stdout: str) -> str:
    lines = (stdout or "").splitlines()
    total_lines: int | None = None
    sample_lines: list[str] = []
    in_sample = False

    for line in lines:
        if line.startswith(_CASE_RESULTS_LINE_COUNT):
            try:
                total_lines = int(line.split("=", 1)[1].strip())
            except ValueError:
                total_lines = None
            continue
        if line.strip() == _CASE_RESULTS_SAMPLE_BEGIN:
            in_sample = True
            sample_lines = []
            continue
        if line.strip() == _CASE_RESULTS_SAMPLE_END:
            in_sample = False
            continue
        if in_sample:
            sample_lines.append(line)

    if total_lines is None and not sample_lines:
        return (
            "case_results summary: unavailable in replay output. If you need to inspect "
            "case behavior, make replay_cmd print concise status/output summaries."
        )

    valid = 0
    invalid = 0
    status_counts: Counter[str] = Counter()
    ok_counts: Counter[str] = Counter()
    numeric_fields: Counter[str] = Counter()
    serialized_fields: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []

    for raw in sample_lines:
        text = raw.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
            if not isinstance(row, dict):
                raise TypeError("not a JSON object")
        except (json.JSONDecodeError, TypeError):
            invalid += 1
            continue
        valid += 1
        status_counts[str(row.get("status", "<missing>"))] += 1
        ok_counts[str(bool(row.get("ok", False))).lower()] += 1
        numeric = row.get("numeric_outputs") if isinstance(row.get("numeric_outputs"), dict) else {}
        serialized = row.get("serialized_outputs") if isinstance(row.get("serialized_outputs"), dict) else {}
        numeric_fields.update(str(k) for k in numeric.keys())
        serialized_fields.update(str(k) for k in serialized.keys())
        if len(samples) < 3:
            samples.append(
                {
                    "case_id": row.get("case_id"),
                    "status": row.get("status"),
                    "ok": row.get("ok"),
                    "exit_code": row.get("exit_code"),
                    "exception_type": row.get("exception_type"),
                    "numeric_outputs": _truncate_observation_value(numeric),
                    "serialized_outputs": _truncate_observation_value(serialized),
                }
            )

    sample_lines_out = []
    for i, sample in enumerate(samples, start=1):
        bits = [
            f"{i}. case_id={sample.get('case_id')}",
            f"status={sample.get('status')}",
            f"ok={str(sample.get('ok')).lower()}",
            f"exit_code={sample.get('exit_code')}",
        ]
        if sample.get("exception_type"):
            bits.append(f"exception_type={sample.get('exception_type')}")
        bits.append(f"numeric_outputs={json.dumps(sample.get('numeric_outputs') or {}, ensure_ascii=False)}")
        bits.append(f"serialized_outputs={json.dumps(sample.get('serialized_outputs') or {}, ensure_ascii=False)}")
        sample_lines_out.append("  " + " ".join(bits))

    return (
        "case_results summary:\n"
        f"- total_lines: {total_lines if total_lines is not None else 'unknown'}\n"
        f"- sampled_lines: {len(sample_lines)}; valid_json_objects: {valid}; invalid_sample_lines: {invalid}\n"
        f"- sampled_status_counts: {dict(status_counts)}\n"
        f"- sampled_ok_counts: {dict(ok_counts)}\n"
        f"- numeric_output_fields: {sorted(numeric_fields)}\n"
        f"- serialized_output_fields: {sorted(serialized_fields)}\n"
        "- sample_case_results:\n"
        + ("\n".join(sample_lines_out) if sample_lines_out else "  (none)")
    )


def _clean_stage_output_tail(text: str, *, max_chars: int = 2000) -> str:
    cleaned: list[str] = []
    in_sample = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped == _CASE_RESULTS_SAMPLE_BEGIN:
            in_sample = True
            continue
        if stripped == _CASE_RESULTS_SAMPLE_END:
            in_sample = False
            continue
        if in_sample:
            continue
        if stripped.startswith(_CASE_RESULTS_LINE_COUNT):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)[-max_chars:]


def _replay_guidance() -> str:
    return (
        "replay guidance:\n"
        "- Replay succeeded and case_results.jsonl is valid/non-empty.\n"
        "- Do not rerun replay unless you changed the harness or generation_plan.\n"
        "- Do NOT call finish_pbt_agent(feasible=True) just because replay passed.\n"
        "- Mutation feedback is only an oracle sanity check. It is NOT evidence that the target survivor was killed.\n"
        "- In this agent loop, you cannot directly observe the final target-survivor differential verdict; that verdict is produced after finish by the evaluator.\n"
        "- Call finish_pbt_agent(feasible=True) only when the harness is ready for evaluator validation: replay passes, case_results are semantic/non-empty, mutation feedback is not MISSED, and the harness is not patch-specific.\n"
        "- Do not write target_survivor_killed=true or name a target survivor as killed unless a target differential tool explicitly reported a mismatch/fail for that survivor.\n"
        "- If replay passes but mutation feedback is MISSED, keep strengthening the oracle/cases; if you cannot, finish_pbt_agent(feasible=False, failure_stage='property_design', failure_reason='replay passed but oracle sanity check missed').\n"
        "- If mutation feedback says MISSED, strengthen the oracle before finishing: add outputs that would change under the patched behavior, not just pass/fail status.\n"
        "- If sampled_status_counts is mostly fail/error on the golden track, debug the harness first: inspect exception_type/serialized_outputs, fix expected values or setup, then rerun build/generate_corpus/replay.\n"
        "- If numeric_output_fields and serialized_output_fields are both empty, the oracle is probably too shallow; record return values, computed states, thrown exception types, or stable serialized object state.\n"
        "- If all sampled cases have identical-looking outputs, add boundary cases that target the survivor's changed behavior and include those distinguishing values in case_results.jsonl."
    )


def _paths_from_patch(text: str) -> list[str]:
    paths: list[str] = []
    for line in (text or "").splitlines():
        m = re.match(r"^\+\+\+ b/(.+)", line) or re.match(r"^--- a/(.+)", line)
        if m:
            p = m.group(1).strip()
            if p and p not in paths and not p.startswith("/dev/"):
                paths.append(p)
    return paths[:200]


def _run_mutation_feedback(
    *,
    ctx: "PbtToolContext",
    instance: dict[str, Any],
    golden: str,
    harness: str,
    build_cmd: str,
    corpus_gen_cmd: str,
    replay_cmd: str,
    pre_install_cmd: str,
    timeout: int,
) -> str:
    """
    Run weak mutation tests after replay succeeds: rule-based variants plus LLM-generated variants.
    Returns a feedback string for the LLM agent.
    """
    rule_min = max(1, int(os.getenv("BRATA_MUTATION_RULE_MIN", "5")))
    rule_cap = max(1, min(int(os.getenv("BRATA_MUTATION_RULE_PER_MAX", "2")), 2))

    rule_mutations = find_rule_based_mutations(
        golden,
        min_total=rule_min,
        per_rule_max=rule_cap,
    )

    llm = get_pbt_llm()
    llm_mutations: list[tuple[str, str]] = []
    llm_skip = ""
    if llm is not None:
        try:
            llm_mutations = invoke_llm_mutation_variants(instance, golden, llm)
        except Exception as exc:  # noqa: BLE001
            llm_skip = f" (LLM mutator error: {exc})"
    else:
        llm_skip = " (no OPENAI_API_KEY / DEEPSEEK_API_KEY — LLM mutator skipped)"

    if not rule_mutations and not llm_mutations:
        return (
            "✅ All 4 stages (apply_patch → build → generate_corpus → replay) passed.\n"
            "ℹ️  Mutation test: no rule-based mutation points in golden patch and no usable LLM variants."
            f"{llm_skip}\n"
            "Mutation sanity evidence is unavailable. Do not claim target_survivor_killed. "
            "Strengthen the oracle/cases if possible, or finish_pbt_agent(feasible=False, "
            "failure_stage='property_design', failure_reason='replay passed but no mutation sanity signal')."
        )

    jobs: list[tuple[str, str, str]] = [
        (desc, patch, "rule") for desc, patch in rule_mutations
    ] + [(desc, patch, "llm") for desc, patch in llm_mutations]

    rule_hits = 0
    llm_hits = 0
    last_golden_sample = ""
    last_mut_sample = ""
    last_label = ""

    for mut_desc, mutated_patch, origin in jobs:
        last_label = mut_desc
        try:
            detected, golden_out, mutated_out = run_docker_mutation_check(
                image=ctx.docker_image,
                container_repo=ctx.container_repo,
                patch_dir=ctx.patch_dir / "mutation_check",
                golden_patch=golden,
                mutated_golden_patch=mutated_patch,
                harness_patch=harness,
                build_cmd=build_cmd,
                corpus_gen_cmd=corpus_gen_cmd,
                replay_cmd=replay_cmd,
                pre_install_cmd=pre_install_cmd,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            return (
                "✅ All 4 stages passed.\n"
                f"⚠️  Mutation test: error during mutation check ({exc}). Skipped.\n"
                "Mutation sanity evidence is unavailable. Do not claim target_survivor_killed. "
                "Strengthen the oracle/cases if possible, or finish with feasible=False."
            )

        last_golden_sample = (golden_out or "(empty)")[:400]
        last_mut_sample = (mutated_out or "(empty / build failed)")[:400]

        if detected:
            if origin == "rule":
                rule_hits += 1
            else:
                llm_hits += 1

    rule_total = len(rule_mutations)
    llm_total = len(llm_mutations)
    total_hits = rule_hits + llm_hits
    total_jobs = len(jobs)

    rule_summary = (
        f"rule-based {rule_hits}/{rule_total} detected"
        if rule_total
        else "rule-based 0 variants (no matching +lines for built-in rules)"
    )
    summary_line = (
        f"Mutation test summary: {rule_summary}, "
        f"LLM {llm_hits}/{llm_total} detected (overall {total_hits}/{total_jobs})."
    )

    if total_hits > 0:
        info = f"ℹ️{llm_skip}\n" if llm_skip else ""
        return (
            "✅ All 4 stages (apply_patch → build → generate_corpus → replay) passed.\n"
            f"✅ {summary_line} "
            "At least one injected defect changed case_results.jsonl — good oracle sanity signal.\n"
            f"{info}"
            "This does NOT prove the target survivor is killed. You may call finish_pbt_agent(feasible=True) "
            "to submit the harness to the evaluator if the detected mutation is aligned with the target behavior "
            "and the oracle is not patch-specific. Do not claim target_survivor_killed unless a target "
            "differential verdict explicitly reports mismatch/fail."
        )

    golden_sample = last_golden_sample
    mutated_sample = last_mut_sample
    miss_info = f"ℹ️{llm_skip}\n\n" if llm_skip else "\n"
    return (
        "✅ All 4 stages (apply_patch → build → generate_corpus → replay) passed.\n"
        f"⚠️  Mutation test MISSED on all variants ({total_jobs} tries, last={last_label}). "
        "Deliberately buggy golden patches produced IDENTICAL case_results.jsonl vs correct — "
        "oracle is likely too weak.\n"
        f"{summary_line}\n"
        f"{miss_info}"
        "ROOT CAUSE: Your harness likely uses status_only comparison (exit code pass/fail) "
        "instead of capturing actual output values.\n\n"
        "ACTION REQUIRED — strengthen your oracle BEFORE calling finish_pbt_agent:\n"
        "  1. Change oracle_spec.compare from 'status_only' to 'exact' or 'serialize_eq'\n"
        "  2. Make your harness write actual output values to case_results.jsonl:\n"
        "     - For C++: record return values, computed numbers, or string representations\n"
        "       e.g.  \"serialized_outputs\": {\"result\": toString(computedValue)}\n"
        "           or \"numeric_outputs\": {\"distance\": computedDistance}\n"
        "     - For Python: record function return values or repr(result)\n"
        "  3. Re-run all 4 stages to verify a mutation is detected\n\n"
        "Example: if your function returns a float, write:\n"
        '  {"case_id": "...", "ok": true, "numeric_outputs": {"result": <actual_value>}}\n\n'
        f"[Debug] golden case_results sample:\n{golden_sample}\n"
        f"[Debug] mutated case_results sample (should differ):\n{mutated_sample}"
    )


def make_pbt_tools(ctx: PbtToolContext) -> list:
    inst = ctx.instance
    sess = ctx.session

    def _normalize_tool_repo_path(file: str) -> tuple[str | None, str]:
        raw = (file or "").replace("\\", "/").strip()
        if raw.startswith("/"):
            return (
                "error: absolute paths are not accepted. Use a repo-relative path from list_repo_dir, "
                "for example 'src/foo.cpp' or 'tests/test_foo.cpp'.",
                "",
            )
        rel = normalize_repo_rel_path(raw)
        if not rel:
            return "error: empty file path", ""
        return None, rel

    def _cat_repo_file_workspace(rel: str) -> tuple[int, str, str]:
        t = min(120, getattr(ctx.budget, "max_build_time", 600))
        g = (inst.get("golden_patch") or "").strip()
        if g:
            return docker_cat_repo_file(
                image=ctx.docker_image.strip(),
                container_repo=ctx.container_repo,
                rel_path=rel,
                golden_patch=inst.get("golden_patch") or "",
                patch_dir=ctx.patch_dir,
                timeout=t,
            )
        return docker_cat_repo_file(
            image=ctx.docker_image.strip(),
            container_repo=ctx.container_repo,
            rel_path=rel,
            timeout=t,
        )

    def _ensure_working_copy(rel_raw: str) -> tuple[str | None, str]:
        path_err, rel = _normalize_tool_repo_path(rel_raw)
        if path_err:
            return path_err, ""
        if rel in sess.working_files:
            return None, rel
        if ctx.docker_image.strip():
            code, out, err = _cat_repo_file_workspace(rel)
            if code == 0:
                sess.baseline_files[rel] = out
                sess.working_files[rel] = out
                return None, rel
            tail = ((err or out) or "")[-1500:]
            return (
                f"error: cannot load {rel} from workspace (exit {code}; golden_patch baseline). {tail}",
                rel,
            )
        sess.baseline_files.setdefault(rel, "")
        sess.working_files[rel] = sess.baseline_files[rel]
        return None, rel

    def _sync_harness_patch() -> None:
        sess.harness_patch = rebuild_extra_test_patch(sess.baseline_files, sess.working_files)

    def _read_only_file_text(rel_raw: str) -> tuple[str | None, str]:
        path_err, rel = _normalize_tool_repo_path(rel_raw)
        if path_err:
            return path_err, ""
        if rel in sess.working_files:
            return None, sess.working_files[rel]
        if not ctx.docker_image.strip():
            return (
                "error: no docker_image — cannot read repo; enable Docker or edit paths already in-session.",
                "",
            )
        code, out, err = _cat_repo_file_workspace(rel)
        if code != 0:
            tail = (err or out)[-1200:]
            return f"error: cannot read {rel} from workspace (exit {code}): {tail}", ""
        return None, out

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _fetch_repo_skeleton() -> str:
        """One-shot docker find to get project skeleton (depth 3, no build artifacts)."""
        if not ctx.docker_image.strip():
            return ""
        t = min(30, getattr(ctx.budget, "max_build_time", 120))
        code, out, _ = docker_list_repo_dir(
            image=ctx.docker_image,
            container_repo=ctx.container_repo,
            max_depth=3,
            timeout=t,
        )
        return out.strip() if code == 0 else ""

    @tool
    def get_task_context(include_full_patch: bool = True, max_chars: int = 24000) -> str:
        """Return unified task context: issue, patches, paths touched, corpus/replay protocol, and repo skeleton."""
        issue = (inst.get("issue_description") or "")[:max_chars]
        golden = inst.get("golden_patch") or ""
        t0 = inst.get("test_patch") or ""
        if not include_full_patch:
            golden = golden[: max_chars // 3]
            t0 = t0[: max_chars // 3]
        else:
            rem = max(0, max_chars - len(issue))
            golden = golden[: rem // 2]
            t0 = t0[: rem // 2]
        paths = _paths_from_patch(golden) + _paths_from_patch(t0)
        skeleton = _fetch_repo_skeleton()
        doc: dict[str, Any] = {
            "instance_id": inst.get("instance_id"),
            "issue_description": issue,
            "golden_patch": golden,
            "test_patch": t0,
            "paths_touched_by_patch": list(dict.fromkeys(paths))[:80],
            "docker_image": ctx.docker_image,
            "container_repo": ctx.container_repo,
            "repo_skeleton": skeleton or "(not available)",
            "patch_agnostic_warning": (
                "IMPORTANT: harness_patch is applied to BOTH golden and candidate tracks. "
                "Only use PUBLIC APIs present in the base image (pre-patch). "
                "Do NOT use functions/types introduced by golden_patch. "
                "Use read_repo_file_base to verify a symbol exists before the patch."
            ),
            "corpus_protocol": {
                "corpus_file_in_container": f"{ctx.container_repo}/{BRATA_CORPUS_REL}",
                "results_file_in_container": f"{ctx.container_repo}/{BRATA_RESULTS_REL}",
                "note": (
                    "Your harness MUST read corpus from the corpus_file path "
                    "and write CaseResult JSONL to the results_file path. "
                    "These paths are fixed by the framework."
                ),
            },
        }
        return json.dumps(doc, ensure_ascii=False, indent=2)

    @tool
    def save_generation_plan(plan_json: str) -> str:
        """
        Validate and save the generation_plan (schema v2).

        The plan must include: schema_version='2', generation_mode, input_domain,
        oracle_spec (with compare type), and replay_spec (with corpus_cmd, replay_cmd, build_cmd).

        These commands will be used to run generate_corpus and replay stages.
        Returns 'ok' or validation errors.
        """
        try:
            doc = json.loads(plan_json)
        except json.JSONDecodeError as e:
            return f"invalid_json: {e}"
        if not isinstance(doc, dict):
            return "invalid_json: root must be object"
        errs = validate_generation_plan(doc)
        if errs:
            return "validation_failed: " + "; ".join(errs)
        replay = doc.get("replay_spec", {})
        for key in ("build_cmd", "corpus_cmd", "corpus_gen_cmd", "replay_cmd", "pre_install_cmd"):
            ok, reason = validate_harness_command_snippet(str(replay.get(key) or ""))
            if not ok:
                return f"validation_failed: replay_spec.{key}: {reason}"
        sess.generation_plan = doc
        sess.log_attempt("save_generation_plan", {
            "generation_mode": doc.get("generation_mode"),
            "oracle_compare": doc.get("oracle_spec", {}).get("compare"),
            "has_corpus_cmd": bool(replay.get("corpus_cmd")),
            "has_replay_cmd": bool(replay.get("replay_cmd")),
        })
        return "ok: generation_plan saved."

    @tool
    def create_file(file: str, content: str) -> str:
        """
        Create a new file in the harness workspace with the given content.

        Use this when the target file does NOT yet exist in the container repo
        (e.g. tests/brata_harness.cpp, scripts/gen_corpus.py).
        The file will appear as a pure addition (+++) in harness_patch.

        - file: repo-relative path (e.g. "tests/brata_harness.cpp")
        - content: full text of the new file

        Returns 'ok' or an error string.
        """
        path_err, rel = _normalize_tool_repo_path(file)
        if path_err:
            return path_err
        if rel in sess.baseline_files and sess.baseline_files[rel]:
            return (
                f"error: {rel} already has a baseline; use replace/insert to edit existing files. "
                "Call read_repo_file first if you are unsure."
            )
        sess.baseline_files[rel] = ""
        sess.working_files[rel] = content
        _sync_harness_patch()
        sess.log_attempt("create_file", {"file": rel, "content_len": len(content)})
        return (
            f"ok: created {rel} ({len(content)} chars); "
            f"harness_patch is {len(sess.harness_patch)} chars."
        )

    @tool
    def replace(file: str, start_line: int, end_line: int, new_text: str) -> str:
        """Replace the inclusive 1-based line range [start_line, end_line] with new_text."""
        err, rel = _ensure_working_copy(file)
        if err:
            return err
        lines = split_lines(sess.working_files[rel])
        new_lines, emsg = apply_replace(lines, start_line, end_line, new_text)
        if new_lines is None:
            return f"replace failed: {emsg}"
        sess.working_files[rel] = join_lines(new_lines)
        _sync_harness_patch()
        sess.log_attempt("replace", {"file": rel, "start_line": start_line, "end_line": end_line})
        return (
            f"ok: replaced lines {start_line}-{end_line} in {rel}; "
            f"harness_patch is {len(sess.harness_patch)} chars."
        )

    @tool
    def insert(
        file: str,
        start_line: int,
        end_line: int,
        position: Literal["before_region", "after_region"],
        text: str,
    ) -> str:
        """Insert text before or after an inclusive line region without deleting existing lines."""
        err, rel = _ensure_working_copy(file)
        if err:
            return err
        lines = split_lines(sess.working_files[rel])
        new_lines, emsg = apply_insert(lines, start_line, end_line, position, text)
        if new_lines is None:
            return f"insert failed: {emsg}"
        sess.working_files[rel] = join_lines(new_lines)
        _sync_harness_patch()
        sess.log_attempt(
            "insert",
            {"file": rel, "start_line": start_line, "end_line": end_line, "position": position},
        )
        return (
            f"ok: inserted ({position}) near lines {start_line}-{end_line} in {rel}; "
            f"harness_patch is {len(sess.harness_patch)} chars."
        )

    @tool
    def list_repo_dir(rel_dir: str = "", max_depth: int = 2) -> str:
        """
        List files/dirs under rel_dir (repo-relative, default = repo root) up to max_depth.
        Use this BEFORE read_repo_file to confirm a file exists and find its exact path.
        max_depth: 1–4 (default 2).
        """
        if not ctx.docker_image.strip():
            return "error: no docker_image configured"
        if (rel_dir or "").replace("\\", "/").strip().startswith("/"):
            return "error: absolute paths are not accepted. rel_dir must be repo-relative, or empty for repo root."
        depth = max(1, min(4, max_depth))
        t = min(30, getattr(ctx.budget, "max_build_time", 120))
        code, out, err = docker_list_repo_dir(
            image=ctx.docker_image,
            container_repo=ctx.container_repo,
            rel_dir=rel_dir,
            max_depth=depth,
            timeout=t,
        )
        if code != 0:
            return f"error (exit {code}): {(err or out)[-800:]}"
        sess.log_attempt("list_repo_dir", {"rel_dir": rel_dir, "max_depth": depth})
        return out.strip() or "(empty)"

    @tool
    def read_repo_file_base(file: str, max_lines: int = 600) -> str:
        """
        Read a repo-relative file from the BASE image (without golden_patch applied).

        Use this to verify that a function, type, or header ALREADY EXISTS in the
        pre-patch codebase before using it in your harness.
        If a symbol is absent here but present in read_repo_file, it was introduced
        by golden_patch and MUST NOT be used in the harness.
        """
        path_err, rel = _normalize_tool_repo_path(file)
        if path_err:
            return path_err
        if not ctx.docker_image.strip():
            return "error: no docker_image configured"
        t = min(120, getattr(ctx.budget, "max_build_time", 600))
        # Explicitly skip golden_patch – read raw base image
        code, out, err = docker_cat_repo_file(
            image=ctx.docker_image.strip(),
            container_repo=ctx.container_repo,
            rel_path=rel,
            golden_patch="",   # no patch applied
            timeout=t,
        )
        if code != 0:
            tail = (err or out)[-800:]
            return f"error: cannot read {rel} from base image (exit {code}): {tail}"
        lines = out.splitlines()
        n = len(lines)
        end = min(n, max(1, max_lines))
        return format_lines_with_line_numbers(f"{rel} [BASE]", lines, start_line=1, end_line=end)

    @tool
    def read_repo_file(file: str, max_lines: int = 600) -> str:
        """Read a repo-relative file with line numbers. First max_lines lines only."""
        err, text = _read_only_file_text(file)
        if err:
            return err
        _, rel = _normalize_tool_repo_path(file)
        lines = text.splitlines()
        n = len(lines)
        end = min(n, max(1, max_lines))
        return format_lines_with_line_numbers(rel, lines, start_line=1, end_line=end)

    @tool
    def read_repo_file_region(file: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read a line range with line numbers. Max span 400 lines."""
        err, text = _read_only_file_text(file)
        if err:
            return err
        _, rel = _normalize_tool_repo_path(file)
        lines = text.splitlines()
        span = max(0, end_line - start_line + 1)
        if span > 400:
            return (
                f"Requested range {start_line}-{end_line} is too large (max 400 lines). "
                "Returning a file outline instead.\n\n"
                + build_file_outline_from_lines(rel, lines)
            )
        content = format_lines_with_line_numbers(rel, lines, start_line=start_line, end_line=end_line)
        if estimate_text_tokens(content) > 8000:
            return (
                "Requested content is too large. Returning outline; request a narrower range.\n\n"
                + build_file_outline_from_lines(rel, lines)
            )
        return content

    @tool
    def read_repo_file_outline(file: str) -> str:
        """Compact structural outline of a file. Use before wide reads."""
        err, text = _read_only_file_text(file)
        if err:
            return err
        _, rel = _normalize_tool_repo_path(file)
        lines = text.splitlines()
        return build_file_outline_from_lines(rel, lines)

    @tool
    def run_in_container(
        stage: Literal["apply_patch", "build", "generate_corpus", "replay"],
    ) -> str:
        """
        Run a validation stage inside a fresh Docker container.

        Stages:
          apply_patch    – verify golden + harness patches apply cleanly
          build          – compile with harness; uses replay_spec.build_cmd from saved generation_plan
          generate_corpus – run corpus_gen_cmd; creates brata_corpus/corpus.jsonl
          replay         – run replay_cmd; reads corpus, writes brata_results/case_results.jsonl

        Call save_generation_plan first so corpus_cmd / replay_cmd / build_cmd are set.
        """
        if not ctx.docker_image.strip():
            msg = "no_docker_image: set instance image_tag and run with Docker enabled."
            sess.last_run_result = {"stage": stage, "exit_code": -1, "stdout": "", "stderr": msg, "failure_type": "config"}
            return msg

        plan = sess.generation_plan or {}
        replay_spec = plan.get("replay_spec") or {}
        build_cmd = ctx.build_cmd or replay_spec.get("build_cmd", "")
        corpus_gen_cmd = ctx.corpus_gen_cmd or replay_spec.get("corpus_cmd", "")
        replay_cmd = ctx.replay_cmd or replay_spec.get("replay_cmd", "")
        pre_install_cmd = replay_spec.get("pre_install_cmd", "")

        golden = inst.get("golden_patch") or ""
        harness = sess.harness_patch or ""

        timeout = ctx.budget.max_build_time
        if stage in ("generate_corpus", "replay"):
            timeout = ctx.budget.max_execute_pbt_time

        code, out, err = run_docker_stage(
            image=ctx.docker_image,
            container_repo=ctx.container_repo,
            patch_dir=ctx.patch_dir,
            golden_patch=golden,
            harness_patch=harness,
            stage=stage,
            build_cmd=build_cmd,
            corpus_gen_cmd=corpus_gen_cmd,
            replay_cmd=replay_cmd,
            pre_install_cmd=pre_install_cmd,
            timeout=timeout,
        )

        failure_type = "none" if code == 0 else "error"
        sess.last_run_result = {
            "stage": stage,
            "exit_code": code,
            "stdout": out[-12000:],
            "stderr": err[-12000:],
            "failure_type": failure_type,
        }
        if stage == "generate_corpus":
            sess.last_corpus_ok = code == 0
        elif stage == "replay":
            sess.last_replay_ok = code == 0

        sess.log_attempt("run_in_container", {"stage": stage, "exit_code": code})

        def _last_n_lines(text: str, n: int = 100) -> str:
            lines = text.splitlines()
            return "\n".join(lines[-n:]) if lines else ""

        if code == 0:
            tail = _clean_stage_output_tail(out or err)
            msg = f"stage={stage} exit_code=0\n--- output tail ---\n{tail}"
            if stage == "replay":
                msg += "\n\n" + _summarize_case_results_from_stdout(out)
                msg += "\n\n" + _replay_guidance()
                # ── 自动弱突变测试 ────────────────────────────────────────────
                mut_feedback = _run_mutation_feedback(
                    ctx=ctx,
                    instance=inst,
                    golden=golden,
                    harness=harness,
                    build_cmd=build_cmd,
                    corpus_gen_cmd=corpus_gen_cmd,
                    replay_cmd=replay_cmd,
                    pre_install_cmd=pre_install_cmd,
                    timeout=timeout,
                )
                msg += "\n\n" + mut_feedback
            return msg
        else:
            # 失败时 stderr/stdout 分开，各取最后 100 行，方便定位具体行号
            parts = [f"stage={stage} exit_code={code}"]
            if err and err.strip():
                parts.append("--- stderr (last 100 lines) ---")
                parts.append(_last_n_lines(err, 100))
            if out and out.strip():
                parts.append("--- stdout (last 100 lines) ---")
                parts.append(_last_n_lines(out, 100))
            if not err.strip() and not out.strip():
                parts.append("(no output)")
            return "\n".join(parts)

    @tool
    def get_last_run_result() -> str:
        """Return last container run: exit_code, stdout, stderr, failure_type."""
        r = sess.last_run_result
        if not r:
            return "no_run_yet"
        return json.dumps(r, ensure_ascii=False, indent=2)

    @tool
    def save_execution_summary(summary_json: str) -> str:
        """Merge JSON into execution_summary (diagnostics)."""
        try:
            data = json.loads(summary_json)
        except json.JSONDecodeError as e:
            return f"invalid_json: {e}"
        if not isinstance(data, dict):
            return "must be a JSON object"
        warnings: list[str] = []
        suspect_keys = [
            key for key in data
            if "target" in str(key).lower() and "kill" in str(key).lower()
        ]
        if suspect_keys:
            warnings.append(
                "warning: do not claim target survivor killed from mutation feedback. "
                "Only a target differential verdict can prove target kill; use neutral fields "
                "like mutation_detection or expected_target_behavior instead."
            )
        sess.execution_summary.update(data)
        sess.log_attempt("save_execution_summary", {"keys": list(data.keys())})
        if warnings:
            return "ok: execution_summary updated.\n" + "\n".join(warnings)
        return "ok: execution_summary updated."

    @tool
    def append_build_fix(shell_snippet: str) -> str:
        """
        Append shell lines to build.sh for env/bootstrap: packages, headers, libs,
        pkg-config, CMake discovery. Use for deps needed to build/link the harness.
        Not for product/test source logic fixes.
        """
        ok, reason = validate_build_snippet(shell_snippet)
        if not ok:
            return reason
        if not sess.build_sh.strip():
            sess.build_sh = initial_build_sh_header()
        sess.build_sh = merge_build_sh(sess.build_sh, shell_snippet.strip())
        sess.log_attempt("append_build_fix", {"lines": len(shell_snippet.splitlines())})
        return "ok: appended to build.sh"

    _FINISH_FAILURE_STAGES = frozenset(
        {"property_design", "patch_apply", "build", "generate_corpus", "replay", "environment", "unknown"}
    )

    @tool
    def finish_pbt_agent(
        feasible: bool,
        failure_stage: str = "",
        failure_reason: str = "",
    ) -> str:
        """
        End single_pbt_agent: declare feasibility and stop.

        Call with feasible=True only when:
          - save_generation_plan succeeded
          - apply_patch + build + generate_corpus + replay all exited 0
          - harness_patch is non-empty
          - case_results contain semantic outputs, not only pass/fail status
          - mutation feedback reports at least one detected injected defect
          - the harness is ready for evaluator validation

        feasible=True does not mean the target survivor was killed. The final
        target-survivor verdict is produced later by the differential evaluator.

        failure_stage must be one of: property_design, patch_apply, build,
        generate_corpus, replay, environment, unknown.
        """
        sess.feasible = feasible
        raw_stage = (failure_stage or "").strip()
        if not feasible and raw_stage:
            sess.failure_stage = raw_stage if raw_stage in _FINISH_FAILURE_STAGES else "unknown"
            note = "" if raw_stage in _FINISH_FAILURE_STAGES else f"[stage normalized: {raw_stage!r} → unknown] "
            sess.failure_reason = (note + (failure_reason or "").strip()).strip() or None
        elif not feasible:
            sess.failure_stage = "unknown"
            sess.failure_reason = failure_reason.strip() or None
        else:
            sess.failure_stage = None
            sess.failure_reason = None
        sess.finished = True
        sess.log_attempt(
            "finish_pbt_agent",
            {"feasible": feasible, "failure_stage": sess.failure_stage},
        )
        return "finished"

    return [
        get_task_context,
        list_repo_dir,
        save_generation_plan,
        create_file,
        replace,
        insert,
        read_repo_file,
        read_repo_file_base,
        read_repo_file_region,
        read_repo_file_outline,
        run_in_container,
        get_last_run_result,
        save_execution_summary,
        append_build_fix,
        finish_pbt_agent,
    ]
