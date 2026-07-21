#!/usr/bin/env python3
"""End-to-end BRATA behavior mutation pipeline.

Stages:
  1. Generate/scan mutants against the original suite.
  2. Feed survived mutants into behavior-gap PBT strengthening.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent.parent


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cost_report(out_dir: Path, mutation_dir: Path, strengthening_dir: Path, stage_timings: dict[str, float]) -> None:
    mutation_timing = _read_json(mutation_dir / "pipeline_timing.json")
    scan_report = _read_json(mutation_dir / "scan" / "report.json")
    llm_mutation_summary = _read_json(mutation_dir / "llm_trajectories" / "summary.json")
    strengthening_summary = _read_json(strengthening_dir / "summary.json")
    report = {
        "stage_timings_sec": stage_timings,
        "mutation_stage": {
            "pipeline_timing": mutation_timing.get("stage_timings_sec", {}),
            "scan_aggregate": scan_report.get("aggregate", {}),
            "llm_mutation_summary": llm_mutation_summary,
        },
        "strengthening_stage": strengthening_summary,
        "files": {
            "mutation_pipeline_timing": str(mutation_dir / "pipeline_timing.json"),
            "mutation_scan_report": str(mutation_dir / "scan" / "report.json"),
            "llm_mutation_summary": str(mutation_dir / "llm_trajectories" / "summary.json"),
            "strengthening_summary": str(strengthening_dir / "summary.json"),
            "strengthening_matrix": str(strengthening_dir / "matrix.csv"),
        },
    }
    (out_dir / "cost_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _run(cmd: list[str]) -> tuple[int, float]:
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.monotonic()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    return rc, round(time.monotonic() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "full_behavior_mutation_pipeline")
    ap.add_argument("--instances", nargs="*", default=[])
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N selected input instances before applying --limit in mutation stages.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Limit instances in mutation scan.")

    ap.add_argument("--candidate-sources", default="rules,llm")
    ap.add_argument("--max-mutants", type=int, default=5)
    ap.add_argument("--llm-variants", type=int, default=3)
    ap.add_argument("--llm-samples", type=int, default=1, help="LLM mutator samples per instance; samples share exploration when >1.")
    ap.add_argument("--llm-temperatures", default="", help="Comma-separated temperatures cycled across LLM samples.")
    ap.add_argument("--no-shared-exploration", action="store_true", help="Disable shared repo exploration for multi-sample LLM mutator.")
    ap.add_argument("--exploration-temperature", type=float, default=0.2)
    ap.add_argument("--max-tool-steps", type=int, default=8)
    ap.add_argument("--apply-repair-rounds", type=int, default=2)
    ap.add_argument("--skip-llm-judge", action="store_true", help="Skip semantic judge for LLM-generated mutations.")
    ap.add_argument("--skip-llm-compile-check", action="store_true", help="Skip compile/build gate for LLM-generated mutations.")
    ap.add_argument("--llm-compile-cmd", default="", help="Compile command for LLM mutation validation. Empty means sanitized build_run.sh.")
    ap.add_argument("--llm-compile-timeout", type=int, default=1200)
    ap.add_argument("--mutation-jsonl", type=Path, default=None)
    ap.add_argument("--skip-llm-generation", action="store_true")

    ap.add_argument("--no-test-patch", action="store_true")
    ap.add_argument("--suite-cmd", default="")
    ap.add_argument("--no-sanitize-build-run", action="store_true")
    ap.add_argument("--repo-dir-template", default="/home/{project_name}")
    ap.add_argument("--image-namespace", default="dongqa930")
    ap.add_argument("--docker-network", default="", help="Docker network mode for mutation containers, e.g. host.")
    ap.add_argument(
        "--use-fix-run",
        action="store_true",
        help="Use /home/fix_run.sh with copied /home/fix.patch and /home/test.patch during mutation scan.",
    )
    ap.add_argument("--http-proxy", default="", help="HTTP proxy to pass into Docker containers and git config.")
    ap.add_argument("--https-proxy", default="", help="HTTPS proxy to pass into Docker containers and git config.")
    ap.add_argument("--no-proxy", default="", help="NO_PROXY value to pass into Docker containers.")
    ap.add_argument("--tool-timeout", type=int, default=300)
    ap.add_argument("--scan-timeout", type=int, default=7200)
    ap.add_argument("--scan-jobs", type=int, default=1, help="Parallel instance jobs in mutation scan stage.")

    ap.add_argument("--strengthen-limit", type=int, default=1, help="Number of instance_id survivor groups to strengthen.")
    ap.add_argument(
        "--strategies",
        default="metamorphic_property,input_family_expansion,negative_or_error_contract,concrete_regression",
    )
    ap.add_argument("--pbt-timeout", type=int, default=7200)
    ap.add_argument("--jobs", type=int, default=1, help="Parallel instance_id groups in strengthening stage.")
    ap.add_argument("--strengthen-repair-rounds", type=int, default=1, help="Extra feedback/retry rounds per strengthening strategy.")
    ap.add_argument(
        "--targeting-mode",
        choices=["per-survivor", "grouped"],
        default="per-survivor",
        help="Strengthening target mode. per-survivor is counterexample-guided; grouped preserves old behavior.",
    )
    ap.add_argument("--model-patch-sources", default="gpt5,qwen3", help="Dataset model patches to evaluate as held-out tests after strengthening.")
    ap.add_argument(
        "--strengthen-source-limits",
        default="",
        help=(
            "Comma-separated survivor source limits per instance group for strengthening, "
            "e.g. rules=3,external=2. LLM-generated mutations are usually source=external."
        ),
    )
    ap.add_argument("--dry-run-strengthening", action="store_true")
    ap.add_argument("--resume-strengthening", action="store_true", help="Reuse existing strengthening strategy_result.json files.")
    ap.add_argument("--skip-strengthening", action="store_true")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")

    mutation_dir = args.out_dir / "mutation"
    strengthening_dir = args.out_dir / "strengthening"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pipeline_t0 = time.monotonic()
    stage_timings: dict[str, float] = {}

    scan_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "original_suite_mutation_pipeline.py"),
        "--input",
        str(args.input),
        "--out-dir",
        str(mutation_dir),
        "--candidate-sources",
        args.candidate_sources,
        "--max-mutants",
        str(args.max_mutants),
        "--llm-variants",
        str(args.llm_variants),
        "--llm-samples",
        str(args.llm_samples),
        "--max-tool-steps",
        str(args.max_tool_steps),
        "--apply-repair-rounds",
        str(args.apply_repair_rounds),
        "--llm-compile-timeout",
        str(args.llm_compile_timeout),
        "--repo-dir-template",
        args.repo_dir_template,
        "--image-namespace",
        args.image_namespace,
        "--tool-timeout",
        str(args.tool_timeout),
        "--scan-timeout",
        str(args.scan_timeout),
        "--scan-jobs",
        str(args.scan_jobs),
    ]
    if args.docker_network:
        scan_cmd += ["--docker-network", args.docker_network]
    if args.use_fix_run:
        scan_cmd.append("--use-fix-run")
    if args.http_proxy:
        scan_cmd += ["--http-proxy", args.http_proxy]
    if args.https_proxy:
        scan_cmd += ["--https-proxy", args.https_proxy]
    if args.no_proxy:
        scan_cmd += ["--no-proxy", args.no_proxy]
    if args.skip_llm_judge:
        scan_cmd.append("--skip-llm-judge")
    if args.skip_llm_compile_check:
        scan_cmd.append("--skip-llm-compile-check")
    if args.llm_temperatures:
        scan_cmd += ["--llm-temperatures", args.llm_temperatures]
    if args.no_shared_exploration:
        scan_cmd.append("--no-shared-exploration")
    if args.exploration_temperature != 0.2:
        scan_cmd += ["--exploration-temperature", str(args.exploration_temperature)]
    if args.llm_compile_cmd:
        scan_cmd += ["--llm-compile-cmd", args.llm_compile_cmd]
    if args.instances:
        scan_cmd += ["--instances", *args.instances]
    if args.offset:
        scan_cmd += ["--offset", str(args.offset)]
    if args.limit:
        scan_cmd += ["--limit", str(args.limit)]
    if args.mutation_jsonl:
        scan_cmd += ["--mutation-jsonl", str(args.mutation_jsonl)]
    if args.skip_llm_generation:
        scan_cmd.append("--skip-llm-generation")
    if args.no_test_patch:
        scan_cmd.append("--no-test-patch")
    if args.suite_cmd:
        scan_cmd += ["--suite-cmd", args.suite_cmd]
    if args.no_sanitize_build_run:
        scan_cmd.append("--no-sanitize-build-run")

    rc, elapsed = _run(scan_cmd)
    stage_timings["mutation_pipeline_sec"] = elapsed
    if rc != 0:
        print(f"mutation stage failed: exit={rc}", file=sys.stderr)
        return rc

    if args.skip_strengthening:
        stage_timings["total_sec"] = round(time.monotonic() - pipeline_t0, 3)
        (args.out_dir / "pipeline_timing.json").write_text(json.dumps({"stage_timings_sec": stage_timings}, indent=2), encoding="utf-8")
        _write_cost_report(args.out_dir, mutation_dir, strengthening_dir, stage_timings)
        print(f"mutation report: {mutation_dir / 'scan' / 'report.json'}")
        return 0

    survivors = mutation_dir / "scan" / "survivors.jsonl"
    if not survivors.exists() or survivors.stat().st_size == 0:
        # Compatibility for reports produced before survivors.jsonl existed.
        survivors = mutation_dir / "scan" / "report.json"
    if not survivors.exists():
        print(f"no survivor input found under {mutation_dir / 'scan'}", file=sys.stderr)
        return 2

    strengthen_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "behavior_gap_strengthening.py"),
        "--input",
        str(args.input),
        "--survivors",
        str(survivors),
        "--out-dir",
        str(strengthening_dir),
        "--strategies",
        args.strategies,
        "--pbt-timeout",
        str(args.pbt_timeout),
        "--jobs",
        str(args.jobs),
        "--repair-rounds",
        str(args.strengthen_repair_rounds),
        "--targeting-mode",
        args.targeting_mode,
        "--model-patch-sources",
        args.model_patch_sources,
    ]
    if args.docker_network:
        strengthen_cmd += ["--docker-network", args.docker_network]
    if args.use_fix_run:
        strengthen_cmd.append("--use-fix-run")
    if args.http_proxy:
        strengthen_cmd += ["--http-proxy", args.http_proxy]
    if args.https_proxy:
        strengthen_cmd += ["--https-proxy", args.https_proxy]
    if args.no_proxy:
        strengthen_cmd += ["--no-proxy", args.no_proxy]
    if args.strengthen_source_limits:
        strengthen_cmd += ["--source-limits", args.strengthen_source_limits]
    if args.strengthen_limit:
        strengthen_cmd += ["--limit", str(args.strengthen_limit)]
    if args.dry_run_strengthening:
        strengthen_cmd.append("--dry-run")
    if args.resume_strengthening:
        strengthen_cmd.append("--resume")

    rc, elapsed = _run(strengthen_cmd)
    stage_timings["behavior_strengthening_sec"] = elapsed
    stage_timings["total_sec"] = round(time.monotonic() - pipeline_t0, 3)
    timing_report = {
        "stage_timings_sec": stage_timings,
        "mutation_timing": str(mutation_dir / "pipeline_timing.json"),
        "mutation_report": str(mutation_dir / "scan" / "report.json"),
        "strengthening_summary": str(strengthening_dir / "summary.json"),
        "strengthening_matrix": str(strengthening_dir / "matrix.csv"),
    }
    (args.out_dir / "pipeline_timing.json").write_text(json.dumps(timing_report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_cost_report(args.out_dir, mutation_dir, strengthening_dir, stage_timings)
    if rc != 0:
        print(f"strengthening stage failed: exit={rc}", file=sys.stderr)
        return rc

    print(f"mutation report: {mutation_dir / 'scan' / 'report.json'}")
    print(f"strengthening matrix: {strengthening_dir / 'matrix.csv'}")
    print(f"pipeline timing: {args.out_dir / 'pipeline_timing.json'}")
    print(f"cost report: {args.out_dir / 'cost_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
