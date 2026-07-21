#!/usr/bin/env python3
"""LLM-as-judge filter for implementation-coupled augmented tests.

This is an offline post-processing step. It does not modify manifests or eval
artifacts; it writes one judgement row per augmented test suite.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pbt_agent.llm_client import get_pbt_llm  # noqa: E402
from src.pbt_agent.token_usage import add_token_usage, extract_token_usage  # noqa: E402


SYSTEM_PROMPT = """You are BEATA's augmented-test coupling judge.

Your task is to decide whether a generated augmented test is a valid behavioral
oracle for the issue, or whether it is coupled to the developer implementation.

Judge the augmented test against the issue description, the developer patch, and
the repository's normal testing style. You may use the developer patch to
understand the repaired behavior, but the test should not require private
implementation details that are not part of the repaired behavior.

Important calibration:
- Many C/C++ project tests are white-box unit tests that directly call library
  functions, parser helpers, formatter helpers, callbacks, or classes that are
  not exposed through a command-line interface. Do NOT reject a test merely
  because it calls such an internal-looking function. If the assertion is about
  the issue-supported semantic behavior of that function/module, it can still be
  a behavioral test.
- Treat a test as behavioral when it checks a stable semantic contract, such as
  parsed value, accepted/rejected input, callback state, error handling, returned
  object properties, serialization/round-trip behavior, or consistency across
  related executions.
- BEATA augmented tests may be implemented as a corpus generator plus a replay
  harness that writes per-case semantic observations to case_results.jsonl. This
  is a valid oracle shape: the downstream differential evaluator compares those
  observations between the golden patch and candidate patch. Do NOT reject a test
  merely because it writes JSONL results instead of using the repository's native
  CHECK/REQUIRE/assert macros. Judge whether the recorded fields are meaningful
  semantic observations tied to the issue.
- Treat a test as implementation-coupled only when it depends on details that a
  correct alternative repair could legitimately change, such as exact private
  helper names introduced by the developer patch, object memory layout, exact
  internal traversal order when not specified, moved-from object state, allocator
  choice, private counters, precise intermediate algorithm steps, or hard-coded
  artifacts of the developer patch rather than the issue behavior.

Labels:
- "behavioral": the test checks behavior that is supported by the issue,
  developer patch intent, public API contract, or externally observable output.
- "implementation_coupled": the test appears to depend on private helper names,
  exact internal control flow, object layout, moved-from state, allocation
  strategy, traversal/order details, or other implementation choices not
  required by the issue.
- "ambiguous": the evidence is insufficient; the test may be behavioral, but
  the issue/developer patch does not clearly specify the asserted behavior.

Use these criteria:
1. issue_supported: the checked behavior is related to the issue and repair.
2. public_behavior: the assertion is observable through the project's normal
   testing surface: public API, CLI output, parser/helper result, error handling,
   serialized output, callback behavior, object property, or documented contract.
3. not_gold_patch_specific: the test does not merely assert the developer patch's
   exact internal implementation.
4. not_private_implementation: the test does not rely on unstable memory/state
   details, unspecified ordering, test-only internals, or helper functions that
   exist only because of the developer patch.
5. oracle_strength: the expected result is specific enough to distinguish
   incomplete repairs without being arbitrary.

Return ONLY valid JSON:

{
  "decision": "accept | reject | manual_review",
  "label": "behavioral | implementation_coupled | ambiguous",
  "criteria": {
    "issue_supported": true,
    "public_behavior": true,
    "not_gold_patch_specific": true,
    "not_private_implementation": true,
    "oracle_strength": true
  },
  "behavior_checked": "short concrete behavior checked by the test",
  "coupling_risk": "short explanation of any implementation-coupling risk",
  "reason": "short final rationale"
}

Decision rules:
- decision="accept" only when label="behavioral" and all criteria are true.
- decision="reject" when label="implementation_coupled".
- decision="manual_review" when label="ambiguous" or evidence is incomplete.

High-precision rejection policy:
- Prefer "accept" for issue-supported semantic tests, even when they are white-box
  unit tests, use custom harnesses, or call helper functions.
- Prefer "manual_review" over "reject" when the test is semantically related but
  you are unsure whether the checked behavior is part of the contract.
- Use "reject" only for clear implementation coupling or clearly invalid oracles.

Calibration examples:

ACCEPT / behavioral:
1. sqlcheck table-name parsing:
   Issue: CREATE TABLE t0(c0 INT) crashes because the parser mishandles the table
   name before '('.
   Augmented test directly calls GetTableName() on variants such as
   "CREATE TABLE t0(c0 INT)" and checks the returned table name.
   Judgement: behavioral. Even if GetTableName is a helper, table-name extraction
   is the repaired semantic behavior. Do not reject merely because the test calls
   the helper instead of running the CLI.

2. CLI11 option/config/env/help behavior:
   Augmented test constructs CLI::App, subcommands, options, config files, or env
   variables and asserts parse/help behavior.
   Judgement: behavioral. This is the normal semantic testing surface for a CLI
   parsing library. Do not reject because it uses library objects directly.

3. open62541pp monitored item callbacks:
   Augmented test constructs multiple monitored items and checks callback-visible
   monitoredItemId/node state.
   Judgement: behavioral. Callback-visible state isolation is externally
   observable through the library API, even if the harness is synthetic.

4. zasm memory operand scale:
   Augmented test constructs/encodes memory operands and checks the effective
   scale for [base + index].
   Judgement: behavioral. The encoded operand properties are the repaired
   externally observable behavior.

5. BEATA corpus/replay oracle:
   Augmented test generates a family of inputs, replays them on the patched
   project, and writes case_results.jsonl fields such as parsed_name,
   roundtrip_wkt, error_kind, callback_id, output_value, status, or ok.
   Judgement: behavioral when these recorded fields are semantic observations
   related to the issue. The downstream evaluator supplies the pass/fail oracle
   by comparing golden and candidate observations. Do not reject just because the
   harness is custom or JSONL-based.

REJECT / implementation_coupled:
1. C++ moved-from state overconstraint:
   Issue only requires that rvalue construction succeeds, but the augmented test
   asserts exact width/height/state of the moved-from source object.
   Judgement: implementation_coupled, because moved-from state is usually not a
   stable public contract.

2. Memory ownership / allocator overconstraint:
   Issue requires C API dumps/loads wrappers, but the augmented test requires a
   specific allocator, free function, internal buffer layout, or exact ownership
   convention not stated by the project contract.
   Judgement: implementation_coupled or ambiguous.

3. Algorithm-internal overconstraint:
   Augmented test asserts a private counter, helper call count, exact traversal
   order not specified by API, exact intermediate state, or a private helper
   introduced only by the developer patch.
   Judgement: implementation_coupled.

4. Invalid oracle:
   The patch only generates a corpus but never replays it, or the replay records
   only non-semantic fields such as case_id/status/ok/runtime with no issue-
   relevant outputs, or its expected outputs are arbitrary and not tied to the
   issue.
   Judgement: reject if clearly invalid; otherwise manual_review. If the replay
   records issue-relevant semantic fields for downstream comparison, it is not
   invalid merely because it lacks native assertions.
"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("LLM response does not contain a JSON object")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("LLM JSON response is not an object")
    return obj


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n...[truncated {len(text) - limit} chars]"


def suite_key(row: dict[str, Any]) -> str:
    return f"{row.get('instance_id')}::{row.get('suite_id')}"


def load_dataset(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["instance_id"]): row for row in read_jsonl(path)}


def load_existing(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    for row in read_jsonl(path):
        if row.get("instance_id") and row.get("suite_id"):
            done.add(suite_key(row))
    return done


def normalize_judgement(doc: dict[str, Any]) -> dict[str, Any]:
    decision = str(doc.get("decision") or "").strip().lower()
    label = str(doc.get("label") or "").strip().lower()
    if decision not in {"accept", "reject", "manual_review"}:
        decision = "manual_review"
    if label not in {"behavioral", "implementation_coupled", "ambiguous"}:
        label = "ambiguous"
    criteria = doc.get("criteria")
    if not isinstance(criteria, dict):
        criteria = {}
    required = [
        "issue_supported",
        "public_behavior",
        "not_gold_patch_specific",
        "not_private_implementation",
        "oracle_strength",
    ]
    normalized_criteria = {key: criteria.get(key) is True for key in required}
    if label == "behavioral" and all(normalized_criteria.values()):
        decision = "accept"
    elif label == "implementation_coupled":
        decision = "reject"
    elif decision == "accept":
        decision = "manual_review"
    return {
        "decision": decision,
        "label": label,
        "criteria": normalized_criteria,
        "behavior_checked": str(doc.get("behavior_checked") or ""),
        "coupling_risk": str(doc.get("coupling_risk") or ""),
        "reason": str(doc.get("reason") or ""),
        "raw_judgement": doc,
    }


def build_prompt(
    *,
    dataset_row: dict[str, Any],
    suite: dict[str, Any],
    test_patch: str,
    args: argparse.Namespace,
) -> str:
    payload = {
        "instance_id": suite.get("instance_id"),
        "repo_url": dataset_row.get("repo_url"),
        "suite_id": suite.get("suite_id"),
        "strategy": suite.get("strategy"),
        "source_survivor": suite.get("source_survivor"),
        "behavior_gap_id": suite.get("behavior_gap_id"),
        "survivor_source": suite.get("survivor_source"),
        "issue_description": truncate(
            str(dataset_row.get("issue_description") or dataset_row.get("problem_statement") or ""),
            args.max_issue_chars,
        ),
        "developer_golden_patch": truncate(str(dataset_row.get("golden_patch") or ""), args.max_patch_chars),
        "original_test_patch_excerpt": truncate(str(dataset_row.get("test_patch") or ""), args.max_test_patch_chars),
        "generated_augmented_test_patch": truncate(test_patch, args.max_aug_patch_chars),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def judge_one(
    *,
    llm: Any,
    dataset_row: dict[str, Any],
    suite: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    patch_path = Path(str(suite.get("test_patch_path") or ""))
    if not patch_path.is_absolute():
        patch_path = ROOT / patch_path
    row: dict[str, Any] = {
        "schema_version": 1,
        "instance_id": suite.get("instance_id"),
        "suite_id": suite.get("suite_id"),
        "strategy": suite.get("strategy"),
        "source_survivor": suite.get("source_survivor"),
        "behavior_gap_id": suite.get("behavior_gap_id"),
        "test_patch_path": str(patch_path.relative_to(ROOT) if patch_path.is_relative_to(ROOT) else patch_path),
        "decision": "manual_review",
        "label": "ambiguous",
        "criteria": {},
        "behavior_checked": "",
        "coupling_risk": "",
        "reason": "",
        "judge_error": "",
        "runtime_sec": 0.0,
        "llm_token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    if not patch_path.exists():
        row["judge_error"] = f"missing test patch: {patch_path}"
        return row

    test_patch = patch_path.read_text(encoding="utf-8", errors="replace")
    prompt = build_prompt(dataset_row=dataset_row, suite=suite, test_patch=test_patch, args=args)
    if args.dry_run:
        row["judge_error"] = "dry_run"
        row["prompt_excerpt"] = truncate(prompt, 2000)
        return row

    t0 = time.monotonic()
    try:
        msg = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
        row["runtime_sec"] = round(time.monotonic() - t0, 3)
        usage = extract_token_usage(msg)
        add_token_usage(row["llm_token_usage"], usage)
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        doc = extract_json_object(text)
        normalized = normalize_judgement(doc)
        row.update(normalized)
        if args.keep_raw_response:
            row["raw_response"] = text
    except Exception as exc:  # noqa: BLE001
        row["runtime_sec"] = round(time.monotonic() - t0, 3)
        row["judge_error"] = str(exc)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Dataset JSONL with issue_description and golden_patch.")
    ap.add_argument(
        "--suite-manifest",
        type=Path,
        required=True,
        action="append",
        help="Augmented suite manifest JSONL. Can be passed multiple times.",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output judgement JSONL.")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Skip rows already present in --out.")
    ap.add_argument("--force", action="store_true", help="Allow overwriting --out when not using --resume.")
    ap.add_argument("--dry-run", action="store_true", help="Do not call LLM; write prompt excerpts.")
    ap.add_argument("--sleep-sec", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--keep-raw-response", action="store_true")
    ap.add_argument(
        "--skip-missing-dataset",
        action="store_true",
        help="Skip suites whose instance_id is not present in --input instead of writing manual_review rows.",
    )
    ap.add_argument("--max-issue-chars", type=int, default=12000)
    ap.add_argument("--max-patch-chars", type=int, default=16000)
    ap.add_argument("--max-test-patch-chars", type=int, default=8000)
    ap.add_argument("--max-aug-patch-chars", type=int, default=16000)
    args = ap.parse_args()

    dataset = load_dataset(args.input)
    suites: list[dict[str, Any]] = []
    seen: set[str] = set()
    wanted = set(args.instances or [])
    for manifest in args.suite_manifest:
        for suite in read_jsonl(manifest):
            iid = str(suite.get("instance_id") or "")
            if wanted and iid not in wanted:
                continue
            key = suite_key(suite)
            if key in seen:
                continue
            seen.add(key)
            suites.append(suite)
    if args.limit:
        suites = suites[: args.limit]

    args.out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.out.exists() and not args.resume and not args.force:
        raise SystemExit(f"{args.out} exists; use --resume or --force")
    if args.out.exists() and args.force and not args.resume:
        args.out.write_text("", encoding="utf-8")
    done = load_existing(args.out) if args.resume else set()

    llm = None if args.dry_run else get_pbt_llm(temperature=args.temperature)
    if llm is None and not args.dry_run:
        raise SystemExit("no LLM configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY")

    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    counts: Counter[str] = Counter()
    submitted = 0
    for idx, suite in enumerate(suites, start=1):
        key = suite_key(suite)
        if key in done:
            continue
        iid = str(suite.get("instance_id") or "")
        dataset_row = dataset.get(iid)
        if not dataset_row:
            if args.skip_missing_dataset:
                continue
            row = {
                "schema_version": 1,
                "instance_id": iid,
                "suite_id": suite.get("suite_id"),
                "decision": "manual_review",
                "label": "ambiguous",
                "judge_error": "instance missing from dataset",
            }
        else:
            row = judge_one(llm=llm, dataset_row=dataset_row, suite=suite, args=args)
        append_jsonl(args.out, row)
        submitted += 1
        counts[str(row.get("decision") or "unknown")] += 1
        add_token_usage(total_usage, row.get("llm_token_usage") or {})
        print(
            f"[{idx}/{len(suites)}] {row.get('instance_id')} {row.get('suite_id')} "
            f"-> {row.get('decision')} / {row.get('label')}",
            flush=True,
        )
        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    all_rows = read_jsonl(args.out) if args.out.exists() else []
    summary = {
        "schema_version": 1,
        "input": str(args.input),
        "suite_manifests": [str(p) for p in args.suite_manifest],
        "out": str(args.out),
        "selected_suites": len(suites),
        "submitted_this_run": submitted,
        "total_judgements": len(all_rows),
        "by_decision": dict(Counter(str(r.get("decision") or "unknown") for r in all_rows)),
        "by_label": dict(Counter(str(r.get("label") or "unknown") for r in all_rows)),
        "token_usage_this_run": total_usage,
    }
    summary_path = args.summary_out
    if summary_path is None:
        summary_path = args.out.with_suffix(".summary.json")
    summary_path = summary_path if summary_path.is_absolute() else ROOT / summary_path
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
