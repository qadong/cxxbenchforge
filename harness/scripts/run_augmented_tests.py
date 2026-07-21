#!/usr/bin/env python3
"""Run model patches against an augmented-test suite manifest."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _path_arg(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Dataset JSONL, usually filtered to normal-pass instances")
    parser.add_argument("--patches", required=True, help="Patch prediction JSON/JSONL")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--jobs", required=True, type=int, help="Parallel workers")
    parser.add_argument("--suite-manifest", required=True, help="Augmented suite manifest JSONL")
    parser.add_argument("--gold-cache-dir", default="", help="Shared gold-run cache directory")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--docker-network", default="host")
    parser.add_argument("--repo-dir-template", default="/home/{project_name}")
    parser.add_argument("--image-namespace", default="dongqa930")
    parser.add_argument("--open-file-limit", type=int, default=4096)
    parser.add_argument("--instances", nargs="*")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-cmd", default="", help="Override suite/default build_run.sh command")
    parser.add_argument("--compare-output", action="store_true", help="Also compare stdout tails for passing candidates")
    parser.add_argument("--no-gold-cache", action="store_true")
    parser.add_argument("--use-fix-run", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--no-sanitize-build-run", action="store_true")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "scripts/evaluate_patches.py",
        "--mode",
        "augmented",
        "--input",
        _path_arg(args.input),
        "--predictions",
        _path_arg(args.patches),
        "--candidate-sources",
        "none",
        "--suite-manifest",
        _path_arg(args.suite_manifest),
        "--out-dir",
        _path_arg(args.out_dir),
        "--jobs",
        str(args.jobs),
        "--timeout",
        str(args.timeout),
        "--repo-dir-template",
        args.repo_dir_template,
        "--image-namespace",
        args.image_namespace,
        "--open-file-limit",
        str(args.open_file_limit),
    ]
    if args.gold_cache_dir:
        cmd += ["--gold-cache-dir", _path_arg(args.gold_cache_dir)]
    if args.docker_network:
        cmd += ["--docker-network", args.docker_network]
    if args.instances:
        cmd += ["--instances", *args.instances]
    if args.offset:
        cmd += ["--offset", str(args.offset)]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.eval_cmd:
        cmd += ["--aug-eval-cmd", args.eval_cmd]
    if args.compare_output:
        cmd.append("--aug-compare-output")
    if args.no_gold_cache:
        cmd.append("--no-gold-cache")
    if args.use_fix_run:
        cmd.append("--use-fix-run")
    if args.force_rerun:
        cmd.append("--force-rerun")
    if args.no_sanitize_build_run:
        cmd.append("--no-sanitize-build-run")

    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
