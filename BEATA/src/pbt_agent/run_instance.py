"""CLI: python -m src.pbt_agent.run_instance — run PBT LangGraph on one instance JSON.

LLM: set OPENAI_API_KEY (optional OPENAI_BASE_URL) or DEEPSEEK_API_KEY. Optional BRATA_PBT_MODEL.

Property JSON: use --pbt-properties, or embed valid ``pbt_properties`` in the instance.

``--extra-test-patch`` skips the ReAct single_pbt_agent and runs programmatic Docker validation only.

``--no-docker`` disables Docker image wiring (tools that need an image will fail unless extra-test-patch-only).

Set DIFFERENTIAL_TEST_CMD for differential_evaluator (required for a full success match).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .graph import invoke_pbt_graph
from .state import PbtAgentState


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run BRATA PBT LangGraph (single_pbt_agent + differential_evaluator).",
    )
    ap.add_argument("--instance-json", required=True, help="JSON file with one SWE-bench instance")
    ap.add_argument("--pbt-properties", default=None, help="Optional path to pbt_properties.json")
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to write artifacts (pbt_properties.json, extra_test.patch, build.sh, …)",
    )
    ap.add_argument(
        "--no-docker",
        action="store_true",
        help="Do not set docker_image from instance image_tag",
    )
    ap.add_argument(
        "--container-repo-dir",
        default="/home/{project_name}",
        help="Container repo path template",
    )
    ap.add_argument(
        "--project-root",
        default=".",
        help="Host project root passed to differential_eval (default .)",
    )
    ap.add_argument(
        "--extra-test-patch",
        default=None,
        help="Unified diff file; skips ReAct LLM single_pbt_agent",
    )
    ap.add_argument(
        "--generation-plan",
        default=None,
        help="Optional path to a JSON file containing a generation_plan object.",
    )
    ap.add_argument("--max-iterations", type=int, default=5, help="Legacy; budget via BRATA_PBT_*")
    ap.add_argument(
        "--repair-rounds",
        type=int,
        default=0,
        help="Internal same-context repair rounds after differential feedback. Reuses Agent messages and tool context.",
    )
    args = ap.parse_args()
    with open(args.instance_json, "r", encoding="utf-8") as f:
        instance = json.load(f)
    if args.extra_test_patch:
        instance = dict(instance)
        instance["harness_patch"] = Path(args.extra_test_patch).read_text(encoding="utf-8")

    generation_plan = instance.get("generation_plan")
    if args.generation_plan:
        generation_plan = json.loads(Path(args.generation_plan).read_text(encoding="utf-8"))
    elif generation_plan is None and args.extra_test_patch:
        sibling_result = Path(args.extra_test_patch).resolve().with_name("pbt_result.json")
        if sibling_result.exists():
            try:
                prior = json.loads(sibling_result.read_text(encoding="utf-8"))
                if isinstance(prior.get("generation_plan"), dict):
                    generation_plan = prior["generation_plan"]
            except (OSError, json.JSONDecodeError):
                pass

    project_root = str(Path(args.project_root).resolve())
    image_tag = (instance.get("image_tag") or "").strip()
    proj = (instance.get("project_name") or "").strip()
    container_repo = args.container_repo_dir.format(project_name=proj or "project")

    docker_image = ""
    if not args.no_docker and image_tag:
        from src.utils import apply_mirror_registry, normalize_brata_image_tag

        prefix = os.environ.get("BRATA_IMAGE_PREFIX", "dongqa930").strip()
        t = image_tag
        if "/" not in t and prefix:
            docker_image = f"{prefix.strip('/')}/{t}"
        else:
            docker_image = normalize_brata_image_tag(t)
        docker_image = apply_mirror_registry(docker_image)

    exec_cmd = os.environ.get("DIFFERENTIAL_TEST_CMD", "").strip() or os.environ.get(
        "BRATA_PBT_EXEC_CMD", ""
    ).strip()

    inner_default = (
        f"cd {container_repo} && "
        "(test -f build_run.sh && bash build_run.sh) || "
        "(test -d build && cmake --build build) || true"
    )
    build_inner = os.environ.get("BRATA_PBT_DOCKER_BUILD_CMD", "").strip() or inner_default

    st: PbtAgentState = {
        "instance": instance,
        "project_root": project_root,
        "output_dir": str(Path(args.output_dir).resolve()) if args.output_dir else None,
        "pbt_properties_path": str(args.pbt_properties) if args.pbt_properties else None,
        "generation_plan": generation_plan if isinstance(generation_plan, dict) else None,
        "docker_image": docker_image,
        "container_repo": container_repo,
        "build_inner_cmd": build_inner,
        "exec_cmd": exec_cmd,
        "use_docker": not args.no_docker,
        "skip_single_agent_llm": bool(args.extra_test_patch),
        "max_iterations": args.max_iterations,
        "pbt_repair_rounds": max(0, args.repair_rounds),
        "pbt_repair_round": 0,
    }
    t0 = time.monotonic()
    final_state = invoke_pbt_graph(st)
    elapsed_sec = time.monotonic() - t0
    out = final_state.get("result") or {}
    out["runtime_sec"] = round(elapsed_sec, 3)
    trajectory = final_state.get("trajectory") or []
    print(json.dumps(out, indent=2, default=str))
    oid = instance.get("instance_id", "unknown")
    if args.output_dir:
        root = Path(args.output_dir)
        root.mkdir(parents=True, exist_ok=True)
        pbt = out.get("pbt_properties")
        if pbt:
            (root / "pbt_properties.json").write_text(json.dumps(pbt, indent=2), encoding="utf-8")
        (root / "extra_test.patch").write_text(out.get("extra_test_patch") or out.get("harness_patch") or "", encoding="utf-8")
        (root / "build.sh").write_text(out.get("build_sh") or "", encoding="utf-8")
        (root / "pbt_execution_summary.json").write_text(
            json.dumps(out.get("pbt_execution_summary") or {}, indent=2),
            encoding="utf-8",
        )
        (root / "synthesizer_log.json").write_text(
            json.dumps(out.get("attempt_logs") or [], indent=2),
            encoding="utf-8",
        )
        (root / "trajectory.json").write_text(
            json.dumps(trajectory, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        (root / "pbt_result.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        try:
            os.chmod(root / "build.sh", 0o755)
        except OSError:
            pass
    sys.exit(0 if out.get("status") == "success" else 1)


if __name__ == "__main__":
    main()
