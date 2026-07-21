#!/usr/bin/env python3
"""Thin wrapper to run normal-mode evaluation on a prediction JSON/JSONL file."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, help="Prediction JSON/JSONL path")
    ap.add_argument("--out-dir", required=True, help="Output directory for evaluation results")
    ap.add_argument("--input", default="build_success.jsonl", help="Base dataset JSONL")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--docker-network", default="host")
    ap.add_argument("--repo-dir-template", default="/home/{project_name}")
    ap.add_argument("--image-namespace", default="dongqa930")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--instances", nargs="*")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--open-file-limit", type=int, default=4096)
    ap.add_argument("--use-fix-run", action="store_true")
    args = ap.parse_args()

    cmd = [
        sys.executable,
        "scripts/evaluate_patches.py",
        "--mode",
        "normal",
        "--input",
        args.input,
        "--predictions",
        args.predictions,
        "--candidate-sources",
        "none",
        "--out-dir",
        args.out_dir,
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
    if args.docker_network:
        cmd += ["--docker-network", args.docker_network]
    if args.offset:
        cmd += ["--offset", str(args.offset)]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.instances:
        cmd += ["--instances", *args.instances]
    if args.force_rerun:
        cmd.append("--force-rerun")
    if args.use_fix_run:
        cmd.append("--use-fix-run")

    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
