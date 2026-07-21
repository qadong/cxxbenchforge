#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill issue quality judgment rows with original task fields by instance_id."
    )
    parser.add_argument("--judgments-file", default="batch_runs/issue_quality_judgments.jsonl")
    parser.add_argument("--task-source-file", default="tasks.jsonl")
    parser.add_argument("--output-file", default="batch_runs/issue_quality_judgments.enriched.jsonl")
    parser.add_argument("--overwrite", action="store_true", help="Replace --judgments-file with the enriched output.")
    return parser.parse_args()


def load_jsonl_by_instance(path: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            instance_id = row.get("instance_id")
            if instance_id:
                data[instance_id] = row
    return data


def normalize_source_task(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "repo": task.get("repo"),
        "pull_number": task.get("pull_number"),
        "base_commit": task.get("base_commit"),
        "problem_statement": task.get("problem_statement"),
        "golden_patch": task.get("patch") or task.get("golden_patch"),
        "test_patch": task.get("test_patch"),
        "hints_text": task.get("hints_text"),
        "created_at": task.get("created_at"),
        "issue_numbers": task.get("issue_numbers"),
    }


def enrich_row(row: dict[str, Any], source: dict[str, dict[str, Any]]) -> dict[str, Any]:
    instance_id = row.get("instance_id")
    source_task = source.get(instance_id, {}) if instance_id else {}
    source_fields = normalize_source_task(source_task)

    enriched = dict(row)
    backfilled: list[str] = []
    for key, value in source_fields.items():
        if value in (None, ""):
            continue
        if key not in enriched or enriched.get(key) in (None, ""):
            enriched[key] = value
            backfilled.append(key)

    # Keep compatibility with both schemas used in this repo.
    if "patch" not in enriched and enriched.get("golden_patch"):
        enriched["patch"] = enriched["golden_patch"]
        backfilled.append("patch")
    if "issue_description" not in enriched and enriched.get("problem_statement"):
        enriched["issue_description"] = enriched["problem_statement"]
        backfilled.append("issue_description")

    enriched["source_backfill"] = {
        "source_file": "tasks.jsonl",
        "found": bool(source_task),
        "fields": sorted(set(backfilled)),
    }
    return enriched


def main() -> int:
    args = parse_args()
    judgments_path = ROOT / args.judgments_file
    source_path = ROOT / args.task_source_file
    output_path = ROOT / args.output_file

    source = load_jsonl_by_instance(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    found = 0
    with judgments_path.open("r", encoding="utf-8") as inp, output_path.open("w", encoding="utf-8") as out:
        for line in inp:
            if not line.strip():
                continue
            row = json.loads(line)
            enriched = enrich_row(row, source)
            found += int(bool(enriched["source_backfill"]["found"]))
            total += 1
            out.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    if args.overwrite:
        judgments_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")
        final_output = judgments_path
    else:
        final_output = output_path

    print(
        json.dumps(
            {
                "input": str(judgments_path.relative_to(ROOT)),
                "output": str(final_output.relative_to(ROOT)),
                "rows": total,
                "matched_tasks": found,
                "missing_tasks": total - found,
                "overwrote_input": bool(args.overwrite),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
