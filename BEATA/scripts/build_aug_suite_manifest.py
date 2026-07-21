#!/usr/bin/env python3
"""Build an augmented-test suite manifest from strengthening outputs."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:180] or "suite"


def _read_matrix(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _include(row: dict[str, str], policy: str) -> bool:
    if row.get("eval_split") != "train":
        return False
    if row.get("candidate_kind") != "survived_mutant":
        return False
    if not row.get("extra_test_patch_path"):
        return False
    verdict = row.get("matrix_verdict")
    if policy == "all":
        return verdict not in {"error", "vacuous"}
    if policy == "killed-only":
        return verdict == "killed"
    if policy == "non-vacuous":
        return verdict != "vacuous" and verdict != "error"
    if policy.startswith("strategy:"):
        strategy = policy.split(":", 1)[1]
        return row.get("strategy") == strategy and verdict not in {"error", "vacuous"}
    raise ValueError(f"unknown policy: {policy}")


def build_manifest(
    strengthening_dirs: list[Path],
    *,
    policy: str,
    default_eval_cmd: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for sdir in strengthening_dirs:
        matrix = sdir / "matrix.csv"
        if not matrix.exists():
            continue
        for row in _read_matrix(matrix):
            if not _include(row, policy):
                continue
            patch_path = row.get("extra_test_patch_path", "")
            resolved = _resolve(patch_path)
            if not resolved.exists() or resolved.stat().st_size == 0:
                continue
            instance_id = row.get("instance_id", "")
            target = row.get("target_survivor_id", "")
            strategy = row.get("strategy", "")
            suite_id = _safe_id(f"{target}_{strategy}")
            key = (instance_id, suite_id, patch_path, default_eval_cmd)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "instance_id": instance_id,
                    "suite_id": suite_id,
                    "strategy": strategy,
                    "test_patch_path": patch_path,
                    "eval_cmd": default_eval_cmd,
                    "source_survivor": target,
                    "survivor_source": row.get("survivor_source", ""),
                    "behavior_gap_id": row.get("behavior_gap_id", ""),
                    "source_matrix": str(matrix.relative_to(ROOT)) if matrix.is_relative_to(ROOT) else str(matrix),
                    "source_verdict": row.get("matrix_verdict", ""),
                }
            )
    return records


def _load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config must be a JSON object: {p}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="JSON config file. CLI args override config values.")
    ap.add_argument("--strengthening-dirs", nargs="+")
    ap.add_argument("--policy", help="all | killed-only | non-vacuous | strategy:<name>")
    ap.add_argument("--default-eval-cmd", help="Eval command for these suites. Empty means use build_run.sh.")
    ap.add_argument("--out")
    args = ap.parse_args()
    config = _load_config(args.config)

    strengthening_dirs = args.strengthening_dirs or config.get("strengthening_dirs")
    policy = args.policy or config.get("policy") or "killed-only"
    default_eval_cmd = args.default_eval_cmd if args.default_eval_cmd is not None else config.get("default_eval_cmd", "")
    out_path = args.out or config.get("out")
    if not strengthening_dirs:
        ap.error("--strengthening-dirs is required unless provided in --config")
    if not out_path:
        ap.error("--out is required unless provided in --config")

    dirs = [Path(p) if Path(p).is_absolute() else ROOT / p for p in strengthening_dirs]
    records = build_manifest(dirs, policy=policy, default_eval_cmd=default_eval_cmd)
    out = Path(out_path)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"n_suites": len(records), "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
