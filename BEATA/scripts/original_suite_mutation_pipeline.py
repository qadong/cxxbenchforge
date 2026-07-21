#!/usr/bin/env python3
"""End-to-end original-suite mutation pipeline.

Stages:
  1. Optionally generate LLM semantic-near mutants.
  2. Run original-suite scan with rules / plausible patches / generated mutants.

This is the one-command entry point for measuring how many dataset instances have
fragile original tests.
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


def _run(cmd: list[str]) -> tuple[int, float]:
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd)
    return proc.returncode, round(time.monotonic() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "original_suite_mutation_pipeline")
    ap.add_argument("--instances", nargs="*", default=[])
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N selected input instances before applying --limit.",
    )
    ap.add_argument("--limit", type=int, default=0)

    ap.add_argument(
        "--candidate-sources",
        default="rules,gpt5,qwen3,llm",
        help="Comma-separated: rules,gpt5,qwen3,llm,external. llm is generated then passed as external.",
    )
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
    ap.add_argument("--mutation-jsonl", type=Path, default=None, help="Extra external mutation JSONL to include.")
    ap.add_argument("--skip-llm-generation", action="store_true", help="Do not call the LLM mutator.")

    ap.add_argument("--no-test-patch", action="store_true")
    ap.add_argument("--suite-cmd", default="")
    ap.add_argument("--no-sanitize-build-run", action="store_true")
    ap.add_argument("--repo-dir-template", default="/home/{project_name}")
    ap.add_argument("--image-namespace", default="dongqa930")
    ap.add_argument("--docker-network", default="", help="Docker network mode for mutation containers, e.g. host.")
    ap.add_argument(
        "--use-fix-run",
        action="store_true",
        help="Use /home/fix_run.sh with copied /home/fix.patch and /home/test.patch during original-suite mutation scan.",
    )
    ap.add_argument("--http-proxy", default="", help="HTTP proxy to pass into Docker containers and git config.")
    ap.add_argument("--https-proxy", default="", help="HTTPS proxy to pass into Docker containers and git config.")
    ap.add_argument("--no-proxy", default="", help="NO_PROXY value to pass into Docker containers.")
    ap.add_argument("--tool-timeout", type=int, default=300)
    ap.add_argument("--scan-timeout", type=int, default=7200)
    ap.add_argument("--scan-jobs", type=int, default=1, help="Parallel instance jobs for original-suite mutation scan.")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    llm_jsonl = args.out_dir / "llm_semantic_mutations.jsonl"
    trajectory_dir = args.out_dir / "llm_trajectories"
    scan_dir = args.out_dir / "scan"

    raw_sources = {x.strip() for x in args.candidate_sources.split(",") if x.strip()}
    should_generate_llm = "llm" in raw_sources and not args.skip_llm_generation
    stage_timings: dict[str, float] = {}
    pipeline_t0 = time.monotonic()

    if should_generate_llm:
        gen_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "generate_semantic_mutations.py"),
            "--input",
            str(args.input),
            "--out",
            str(llm_jsonl),
            "--trajectory-dir",
            str(trajectory_dir),
            "--variants",
            str(args.llm_variants),
            "--samples",
            str(args.llm_samples),
            "--max-tool-steps",
            str(args.max_tool_steps),
            "--repo-dir-template",
            args.repo_dir_template,
            "--image-namespace",
            args.image_namespace,
            "--tool-timeout",
            str(args.tool_timeout),
            "--apply-repair-rounds",
            str(args.apply_repair_rounds),
            "--compile-timeout",
            str(args.llm_compile_timeout),
        ]
        if args.docker_network:
            gen_cmd += ["--docker-network", args.docker_network]
        if args.http_proxy:
            gen_cmd += ["--http-proxy", args.http_proxy]
        if args.https_proxy:
            gen_cmd += ["--https-proxy", args.https_proxy]
        if args.no_proxy:
            gen_cmd += ["--no-proxy", args.no_proxy]
        if args.llm_temperatures:
            gen_cmd += ["--temperatures", args.llm_temperatures]
        if args.no_shared_exploration:
            gen_cmd.append("--no-shared-exploration")
        if args.exploration_temperature != 0.2:
            gen_cmd += ["--exploration-temperature", str(args.exploration_temperature)]
        if args.skip_llm_judge:
            gen_cmd.append("--skip-llm-judge")
        if args.skip_llm_compile_check:
            gen_cmd.append("--skip-llm-compile-check")
        if args.llm_compile_cmd:
            gen_cmd += ["--compile-cmd", args.llm_compile_cmd]
        if args.no_sanitize_build_run:
            gen_cmd.append("--no-sanitize-build-run")
        if args.instances:
            gen_cmd += ["--instances", *args.instances]
        if args.offset:
            gen_cmd += ["--offset", str(args.offset)]
        if args.limit:
            gen_cmd += ["--limit", str(args.limit)]
        rc, elapsed = _run(gen_cmd)
        stage_timings["llm_mutation_generation_sec"] = elapsed
        if rc != 0:
            print(f"LLM mutation generation failed: exit={rc}", file=sys.stderr)
            non_llm_sources = raw_sources.intersection({"rules", "gpt5", "qwen3", "external"})
            if not non_llm_sources:
                return rc
            print("continuing with non-LLM candidate sources", file=sys.stderr)

    scan_sources: list[str] = []
    for source in ("rules", "gpt5", "qwen3"):
        if source in raw_sources:
            scan_sources.append(source)
    external_files: list[Path] = []
    if "llm" in raw_sources and llm_jsonl.exists() and llm_jsonl.stat().st_size > 0:
        external_files.append(llm_jsonl)
    if "external" in raw_sources and args.mutation_jsonl is not None:
        external_files.append(args.mutation_jsonl)

    mutation_jsonl = None
    if external_files:
        mutation_jsonl = args.out_dir / "combined_external_mutations.jsonl"
        with mutation_jsonl.open("w", encoding="utf-8") as out:
            for path in external_files:
                if path.exists():
                    text = path.read_text(encoding="utf-8")
                    out.write(text)
                    if text and not text.endswith("\n"):
                        out.write("\n")
        scan_sources.append("external")

    if not scan_sources:
        print("No scanner candidate sources selected.", file=sys.stderr)
        return 2

    scan_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "original_suite_mutation_scan.py"),
        "--input",
        str(args.input),
        "--out-dir",
        str(scan_dir),
        "--candidate-sources",
        ",".join(scan_sources),
        "--max-mutants",
        str(args.max_mutants),
        "--repo-dir-template",
        args.repo_dir_template,
        "--image-namespace",
        args.image_namespace,
        "--timeout",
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
    if args.instances:
        scan_cmd += ["--instances", *args.instances]
    if args.offset:
        scan_cmd += ["--offset", str(args.offset)]
    if args.limit:
        scan_cmd += ["--limit", str(args.limit)]
    if mutation_jsonl is not None:
        scan_cmd += ["--mutation-jsonl", str(mutation_jsonl)]
    if args.no_test_patch:
        scan_cmd.append("--no-test-patch")
    if args.suite_cmd:
        scan_cmd += ["--suite-cmd", args.suite_cmd]
    if args.no_sanitize_build_run:
        scan_cmd.append("--no-sanitize-build-run")

    rc, elapsed = _run(scan_cmd)
    stage_timings["original_suite_scan_sec"] = elapsed
    stage_timings["total_sec"] = round(time.monotonic() - pipeline_t0, 3)
    timing_report = {
        "stage_timings_sec": stage_timings,
        "llm_trajectory_summary": str(trajectory_dir / "summary.json"),
        "scan_report": str(scan_dir / "report.json"),
    }
    (args.out_dir / "pipeline_timing.json").write_text(json.dumps(timing_report, indent=2, ensure_ascii=False), encoding="utf-8")
    if rc == 0:
        print(f"pipeline report: {scan_dir / 'report.json'}")
        print(f"pipeline timing: {args.out_dir / 'pipeline_timing.json'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
