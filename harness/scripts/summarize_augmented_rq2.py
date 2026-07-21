#!/usr/bin/env python3
"""Summarize combined augmented-eval results for RQ2 tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOTS = [
    ROOT / "results" / "eval_augmented_alltools_on_14",
    ROOT / "results" / "eval_augmented_alltools_on_manifest_missing10",
]
OUT_DIR = ROOT / "results" / "rq2_augmented_combined"
COVERAGE = ROOT / "results" / "patch_location_metrics" / "normal_pass_union_augmented_coverage.json"

RUN_LABELS = {
    "agentless_gpt5": ("Agentless", "GPT-5"),
    "agentless_ds_v4": ("Agentless", "DeepSeek-V4-Flash"),
    "agentless_ds_v32": ("Agentless", "DeepSeek-V3.2"),
    "agentless_qwen3": ("Agentless", "Qwen3-Coder"),
    "openhands_gpt5": ("OpenHands", "GPT-5"),
    "openhands_ds_v4": ("OpenHands", "DeepSeek-V4-Flash"),
    "openhands_ds_v32": ("OpenHands", "DeepSeek-V3.2"),
    "openhands_qwen3": ("OpenHands", "Qwen3-Coder"),
    "mswe_gpt5": ("SWE-Agent", "GPT-5"),
    "mswe_ds_v4": ("SWE-Agent", "DeepSeek-V4-Flash"),
    "mswe_ds_v32": ("SWE-Agent", "DeepSeek-V3.2"),
    "mswe_qwen3": ("SWE-Agent", "Qwen3-Coder"),
}
RUN_ORDER = [
    "openhands_gpt5",
    "openhands_ds_v4",
    "openhands_ds_v32",
    "openhands_qwen3",
    "mswe_gpt5",
    "mswe_ds_v4",
    "mswe_ds_v32",
    "mswe_qwen3",
    "agentless_gpt5",
    "agentless_ds_v4",
    "agentless_ds_v32",
    "agentless_qwen3",
]
PATTERN_LABELS = {
    "concrete_regression": "RR",
    "input_family_expansion": "VIG",
    "metamorphic_property": "RC",
    "negative_or_error_contract": "IEC",
}
PATTERN_ORDER = ["RR", "VIG", "RC", "IEC"]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_valid(row: dict) -> bool:
    return row.get("gold_status") == "pass" and row.get("verdict") != "invalid_aug_test"


def pct(num: int, den: int) -> float:
    return round((num / den * 100.0), 2) if den else 0.0


def collect() -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, set[str]]]:
    rows_by_run: dict[str, list[dict]] = defaultdict(list)
    reports_by_run: dict[str, list[dict]] = defaultdict(list)
    submitted_by_run: dict[str, set[str]] = defaultdict(set)
    for root in INPUT_ROOTS:
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir():
                continue
            run = run_dir.name
            result_path = run_dir / "augmented" / "results.jsonl"
            report_path = run_dir / "augmented" / "run_report.json"
            if result_path.exists():
                rows_by_run[run].extend(read_jsonl(result_path))
            if report_path.exists():
                report = read_json(report_path)
                reports_by_run[run].append(report)
                submitted_by_run[run].update(str(i) for i in report.get("submitted_ids", []))
    return rows_by_run, reports_by_run, submitted_by_run


def candidate_key(run: str, row: dict) -> tuple[str, str, str]:
    return (run, str(row.get("instance_id")), str(row.get("candidate_id")))


def summarize_agent_impact(rows_by_run: dict[str, list[dict]], submitted_by_run: dict[str, set[str]]) -> list[dict]:
    out: list[dict] = []
    for run in RUN_ORDER:
        framework, model = RUN_LABELS[run]
        submitted = submitted_by_run.get(run, set())
        detected = {
            str(row.get("instance_id"))
            for row in rows_by_run.get(run, [])
            if is_valid(row) and row.get("verdict") == "killed"
        }
        orig = len(submitted)
        exposed = len(detected)
        out.append(
            {
                "run": run,
                "framework": framework,
                "model": model,
                "orig": orig,
                "str": orig - exposed,
                "exposed_num": exposed,
                "exposed_rate": pct(exposed, orig),
                "exposed_ids": sorted(detected),
            }
        )
    return out


def summarize_patterns(rows_by_run: dict[str, list[dict]]) -> list[dict]:
    by_pattern = {
        label: {
            "instances": set(),
            "tests": set(),
            "killed_rows": 0,
            "valid_rows": 0,
            "exposed_agents": set(),
            "unique_agents": set(),
        }
        for label in PATTERN_ORDER
    }
    union = {
        "instances": set(),
        "tests": set(),
        "killed_rows": 0,
        "valid_rows": 0,
        "exposed_agents": set(),
    }
    agent_to_patterns: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for run, rows in rows_by_run.items():
        for row in rows:
            label = PATTERN_LABELS.get(str(row.get("strategy")))
            if label is None or not is_valid(row):
                continue
            iid = str(row.get("instance_id"))
            suite = str(row.get("suite_id"))
            key = candidate_key(run, row)
            bucket = by_pattern[label]
            bucket["instances"].add(iid)
            bucket["tests"].add((iid, suite))
            bucket["valid_rows"] += 1
            union["instances"].add(iid)
            union["tests"].add((iid, suite))
            union["valid_rows"] += 1
            if row.get("verdict") == "killed":
                bucket["killed_rows"] += 1
                bucket["exposed_agents"].add(key)
                union["killed_rows"] += 1
                union["exposed_agents"].add(key)
                agent_to_patterns[key].add(label)

    for key, labels in agent_to_patterns.items():
        if len(labels) == 1:
            by_pattern[next(iter(labels))]["unique_agents"].add(key)

    rows: list[dict] = []
    for label in PATTERN_ORDER:
        bucket = by_pattern[label]
        rows.append(
            {
                "pattern": label,
                "instances": len(bucket["instances"]),
                "tests": len(bucket["tests"]),
                "killed_rows": bucket["killed_rows"],
                "valid_rows": bucket["valid_rows"],
                "exposed_agents": len(bucket["exposed_agents"]),
                "unique_agents": len(bucket["unique_agents"]),
            }
        )
    rows.append(
        {
            "pattern": "Union",
            "instances": len(union["instances"]),
            "tests": len(union["tests"]),
            "killed_rows": union["killed_rows"],
            "valid_rows": union["valid_rows"],
            "exposed_agents": len(union["exposed_agents"]),
            "unique_agents": None,
        }
    )
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def latex_agent_table(rows: list[dict]) -> str:
    lines = []
    last_framework = None
    for row in rows:
        fw = row["framework"] if row["framework"] != last_framework else ""
        last_framework = row["framework"]
        lines.append(
            f"{fw} & {row['model']} & {row['orig']} & {row['str']} & "
            f"{row['exposed_num']} & {row['exposed_rate']:.2f} \\\\"
        )
    return "\n".join(lines) + "\n"


def latex_pattern_table(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        unique = "--" if row["unique_agents"] is None else str(row["unique_agents"])
        killed_surv = f"{row['killed_rows']}/{row['valid_rows']}"
        lines.append(
            f"{row['pattern']} & {row['instances']} & {row['tests']} & "
            f"{killed_surv} & {row['exposed_agents']} & {unique} \\\\"
        )
    return "\n".join(lines) + "\n"


def coverage_delta(submitted_by_run: dict[str, set[str]]) -> dict:
    evaluated = set().union(*submitted_by_run.values()) if submitted_by_run else set()
    if not COVERAGE.exists():
        return {"evaluated_manifest_subset_ids": sorted(evaluated)}
    coverage = read_json(COVERAGE)
    normal_pass_union = set(str(i) for ids in coverage.get("normal_pass_by_source", {}).values() for i in ids)
    before_covered = normal_pass_union - set(str(i) for i in coverage.get("missing_ids", []))
    now_covered = before_covered | evaluated
    remaining = normal_pass_union - now_covered
    return {
        "normal_pass_union": len(normal_pass_union),
        "previous_covered": len(before_covered),
        "new_evaluated_union": len(evaluated),
        "combined_covered": len(now_covered),
        "remaining_uncovered": len(remaining),
        "remaining_uncovered_ids": sorted(remaining),
        "evaluated_manifest_subset_ids": sorted(evaluated),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_by_run, reports_by_run, submitted_by_run = collect()
    agent_rows = summarize_agent_impact(rows_by_run, submitted_by_run)
    pattern_rows = summarize_patterns(rows_by_run)
    coverage = coverage_delta(submitted_by_run)
    summary = {
        "input_roots": [str(p.relative_to(ROOT)) for p in INPUT_ROOTS],
        "runs_with_reports": {run: len(reports) for run, reports in sorted(reports_by_run.items())},
        "agent_impact": agent_rows,
        "pattern_contribution": pattern_rows,
        "coverage_delta": coverage,
    }
    (OUT_DIR / "rq2_combined_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(
        OUT_DIR / "rq2_agent_impact.csv",
        agent_rows,
        ["run", "framework", "model", "orig", "str", "exposed_num", "exposed_rate"],
    )
    write_csv(
        OUT_DIR / "rq2_pattern_contribution.csv",
        pattern_rows,
        ["pattern", "instances", "tests", "killed_rows", "valid_rows", "exposed_agents", "unique_agents"],
    )
    (OUT_DIR / "rq2_agent_impact_table.tex").write_text(latex_agent_table(agent_rows), encoding="utf-8")
    (OUT_DIR / "rq2_pattern_contribution_table.tex").write_text(latex_pattern_table(pattern_rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
