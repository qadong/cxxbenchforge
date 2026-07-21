#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FIELD_MAP = {
    "base_commit": "base_commit",
    "issue_base_commit": "base_commit",
    "golden_patch": "patch",
    "test_patch": "test_patch",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill evaluate_patches.py fields in a build_success JSONL from task JSONL rows."
    )
    parser.add_argument("--input-file", default="build_success_new_19.jsonl")
    parser.add_argument("--tasks-file", default="tasks.jsonl")
    parser.add_argument("--output-file", default=None, help="Default: overwrite --input-file unless --dry-run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite fields even when already present.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    input_path = ROOT / args.input_file
    tasks_path = ROOT / args.tasks_file
    output_path = ROOT / (args.output_file or args.input_file)

    rows = load_jsonl(input_path)
    tasks = load_jsonl(tasks_path)
    task_by_id = {task["instance_id"]: task for task in tasks if task.get("instance_id")}

    missing_instances: list[str] = []
    updated_rows = 0
    updated_fields = 0
    for row in rows:
        instance_id = row.get("instance_id")
        task = task_by_id.get(instance_id)
        if task is None:
            missing_instances.append(str(instance_id))
            continue

        row_changed = False
        for target_field, source_field in FIELD_MAP.items():
            if target_field in row and row[target_field] is not None and not args.overwrite:
                continue
            if source_field not in task:
                raise KeyError(f"task {instance_id} is missing {source_field}")
            row[target_field] = task[source_field]
            updated_fields += 1
            row_changed = True
        if row_changed:
            updated_rows += 1

    result = {
        "input_file": args.input_file,
        "tasks_file": args.tasks_file,
        "output_file": args.output_file or args.input_file,
        "rows": len(rows),
        "matched_rows": len(rows) - len(missing_instances),
        "updated_rows": updated_rows,
        "updated_fields": updated_fields,
        "missing_instances": missing_instances,
        "dry_run": args.dry_run,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if missing_instances:
        return 1
    if args.dry_run:
        return 0

    if output_path == input_path:
        backup_path = input_path.with_name(input_path.name + ".bak_before_eval_field_backfill")
        if not backup_path.exists():
            shutil.copy2(input_path, backup_path)
    write_jsonl(output_path, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
