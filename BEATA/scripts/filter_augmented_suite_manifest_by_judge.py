#!/usr/bin/env python3
"""Filter augmented suite manifests using LLM coupling-judge outputs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("instance_id") or ""), str(row.get("suite_id") or "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite-manifest", type=Path, required=True, action="append")
    ap.add_argument("--judge", type=Path, required=True, action="append")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--keep-decisions",
        default="accept",
        help="Comma-separated judge decisions to keep, e.g. accept or accept,manual_review.",
    )
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    keep = {x.strip() for x in args.keep_decisions.split(",") if x.strip()}
    judgements: dict[tuple[str, str], dict[str, Any]] = {}
    for path in args.judge:
        for row in read_jsonl(path):
            judgements[key(row)] = row

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    missing_judge = 0
    seen: set[tuple[str, str]] = set()
    for manifest in args.suite_manifest:
        for suite in read_jsonl(manifest):
            k = key(suite)
            if k in seen:
                continue
            seen.add(k)
            judge = judgements.get(k)
            if not judge:
                missing_judge += 1
                dropped.append({**suite, "filter_reason": "missing_judge"})
                continue
            decision = str(judge.get("decision") or "")
            out_row = {
                **suite,
                "coupling_judge_decision": decision,
                "coupling_judge_label": str(judge.get("label") or ""),
                "coupling_judge_reason": str(judge.get("reason") or ""),
            }
            if decision in keep:
                kept.append(out_row)
            else:
                dropped.append(out_row)

    write_jsonl(args.out, kept)
    summary = {
        "suite_manifests": [str(p) for p in args.suite_manifest],
        "judge_files": [str(p) for p in args.judge],
        "out": str(args.out),
        "keep_decisions": sorted(keep),
        "input_suites": len(seen),
        "kept_suites": len(kept),
        "dropped_suites": len(dropped),
        "missing_judge": missing_judge,
        "kept_by_strategy": dict(Counter(str(r.get("strategy") or "") for r in kept)),
        "dropped_by_decision": dict(Counter(str(r.get("coupling_judge_decision") or r.get("filter_reason") or "") for r in dropped)),
        "dropped_by_label": dict(Counter(str(r.get("coupling_judge_label") or r.get("filter_reason") or "") for r in dropped)),
    }
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
