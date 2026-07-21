#!/usr/bin/env python3
"""Compute apply/compile/pass rates for selected normal eval result files.

Denominator is all instances in build_success.jsonl. Missing eval rows count as
not applied, not compiled, and not passed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUILD_SUCCESS = ROOT / "build_success.jsonl"
OUT_DIR = ROOT / "results" / "patch_location_metrics"

RESULT_FILES = {
    ("agentless", "ds_v32"): ROOT / "results/eval_normal_agentless_ds_v32_build_success/normal/results.jsonl",
    ("agentless", "ds_v4"): ROOT / "results/eval_normal_agentless_ds_v4_build_success/normal/results.jsonl",
    ("agentless", "gpt5"): ROOT / "results/eval_normal_agentless_gpt5_build_success/normal/results.jsonl",
    ("agentless", "qwen3"): ROOT / "results/eval_normal_agentless_qwen3_build_success/normal/results.jsonl",
    ("openhands", "ds_v32"): ROOT / "results/eval_normal_openhands_ds_v32_build_success/normal/results.jsonl",
    ("openhands", "ds_v4"): ROOT / "results/eval_normal_openhands_ds_v4_flash_full/normal/results.jsonl",
    ("openhands", "gpt5"): ROOT / "results/eval_normal_openhands_gpt5_build_success/normal/results.jsonl",
    ("openhands", "qwen3"): ROOT / "results/eval_normal_openhands_qwen3_build_success/normal/results.jsonl",
    ("mswe", "ds_v32"): ROOT / "results/eval_normal_mswe_dsv32_full/normal/results.jsonl",
    ("mswe", "ds_v4"): ROOT / "results/eval_normal_mswe_ds_v4_flash_full/normal/results.jsonl",
    ("mswe", "gpt5"): ROOT / "results/eval_normal_mswe_gpt-5_full/normal/results.jsonl",
    ("mswe", "qwen3"): ROOT / "results/eval_normal_mswe_qwen3_full/normal/results.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def apply_ok(row: dict[str, Any]) -> bool:
    phase = str(row.get("failure_phase") or "")
    status = str(row.get("status") or "")
    if phase in {"apply", "suite_config"} or status == "apply_error":
        return False
    text = ((row.get("stderr_tail") or "") + (row.get("stdout_tail") or "")).lower()
    return "apply_fail:candidate" not in text and "apply_fail:suite" not in text


def compile_ok(row: dict[str, Any]) -> bool:
    if not apply_ok(row):
        return False
    phase = str(row.get("failure_phase") or "")
    status = str(row.get("status") or "")
    return phase != "build_or_compile" and status != "build_error"


def pass_ok(row: dict[str, Any]) -> bool:
    return row.get("verdict") == "pass" or row.get("status") == "pass"


def rate(num: int, den: int) -> float:
    return round(num / den, 6)


def main() -> int:
    dataset_ids = [str(row["instance_id"]) for row in read_jsonl(BUILD_SUCCESS)]
    dataset_id_set = set(dataset_ids)
    denominator = len(dataset_ids)
    summaries: list[dict[str, Any]] = []

    for (tool, model), path in RESULT_FILES.items():
        rows_by_id: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(path):
            iid = str(row.get("instance_id") or "")
            if iid in dataset_id_set:
                rows_by_id[iid] = row

        applied = sum(1 for row in rows_by_id.values() if apply_ok(row))
        compiled = sum(1 for row in rows_by_id.values() if compile_ok(row))
        passed = sum(1 for row in rows_by_id.values() if pass_ok(row))
        summaries.append(
            {
                "tool": tool,
                "model": model,
                "result_file": str(path.relative_to(ROOT)),
                "denominator": denominator,
                "evaluated": len(rows_by_id),
                "missing": denominator - len(rows_by_id),
                "apply_ok": applied,
                "apply_rate": rate(applied, denominator),
                "compile_ok": compiled,
                "compile_rate": rate(compiled, denominator),
                "pass": passed,
                "pass_rate": rate(passed, denominator),
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "apply_compile_pass_summary.json"
    json_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = OUT_DIR / "apply_compile_pass_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    for row in summaries:
        print(
            f"{row['tool']}/{row['model']}: "
            f"apply={row['apply_ok']}/{denominator} ({row['apply_rate'] * 100:.2f}%) "
            f"compile={row['compile_ok']}/{denominator} ({row['compile_rate'] * 100:.2f}%) "
            f"pass={row['pass']}/{denominator} ({row['pass_rate'] * 100:.2f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
