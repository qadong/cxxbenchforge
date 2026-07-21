import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxxcrafter import CXXCrafter
from issue_instance.github_issue_instance import IssueInstance


def resolve_input_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return ROOT / path


def load_env_file(env_file: Path) -> None:
    if not env_file.exists():
        raise FileNotFoundError(f"env file not found: {env_file}")
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip("'").strip('"')


def load_task(tasks_file: Path, index: int) -> dict:
    with tasks_file.open("r", encoding="utf-8") as f:
        for current_index, line in enumerate(f):
            if current_index == index:
                return normalize_task(json.loads(line))
    raise IndexError(f"task index {index} out of range for {tasks_file}")


def repo_url_to_name(repo_url: str) -> str:
    value = repo_url.strip()
    if value.startswith("https://github.com/"):
        value = value[len("https://github.com/") :]
    if value.startswith("git@github.com:"):
        value = value[len("git@github.com:") :]
    if value.endswith(".git"):
        value = value[:-4]
    return value.strip("/")


def normalize_task(task: dict) -> dict:
    if "repo" in task and "base_commit" in task and "patch" in task and "problem_statement" in task:
        return task

    normalized = dict(task)
    if "repo" not in normalized and normalized.get("repo_url"):
        normalized["repo"] = repo_url_to_name(str(normalized["repo_url"]))
    if "base_commit" not in normalized and normalized.get("issue_base_commit"):
        normalized["base_commit"] = normalized["issue_base_commit"]
    if "patch" not in normalized and normalized.get("golden_patch"):
        normalized["patch"] = normalized["golden_patch"]
    if "problem_statement" not in normalized and normalized.get("issue_description"):
        normalized["problem_statement"] = normalized["issue_description"]
    if "test_patch" not in normalized and normalized.get("test_patch") is None:
        normalized["test_patch"] = ""
    return normalized


def ensure_repo(repo_path: Path, repo_name: str, base_commit: str, clone_if_missing: bool) -> Path:
    if repo_path.exists():
        subprocess.run(["git", "-C", str(repo_path), "checkout", base_commit], check=True)
        return repo_path

    if not clone_if_missing:
        raise FileNotFoundError(f"repo not found: {repo_path}")

    repo_url = f"https://github.com/{repo_name}.git"
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", repo_url, str(repo_path)], check=True)
    subprocess.run(["git", "-C", str(repo_path), "checkout", base_commit], check=True)
    return repo_path


def infer_existing_image_tag(instance_id: str, default_image_tag: str) -> str:
    result_path = ROOT / "pipeline_results" / f"{instance_id}.json"
    if not result_path.exists():
        return default_image_tag
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_image_tag
    for phase in payload.get("phases", []):
        if phase.get("name") == "build_base_image" and phase.get("success"):
            details = phase.get("details") or {}
            image_tag = details.get("image_tag")
            if image_tag:
                return image_tag
    return default_image_tag


def derive_experiment_name(args: argparse.Namespace) -> str | None:
    if args.experiment_name:
        return args.experiment_name
    if args.disable_cog and args.disable_in_container_debugger:
        return "no_cog_no_debug"
    if args.disable_cog:
        return "no_cog"
    if args.disable_in_container_debugger:
        return "no_debug"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one task from tasks.jsonl through CXXCrafter.")
    parser.add_argument("--tasks-file", default="tasks.jsonl")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--repo-root", default="data")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--no-env", action="store_true")
    parser.add_argument("--clone-if-missing", action="store_true")
    parser.add_argument(
        "--start-from",
        choices=["full", "verify"],
        default="full",
        help="Use 'verify' to reuse an existing image and skip Dockerfile generation/build.",
    )
    parser.add_argument("--image-tag", default=None, help="Image tag to reuse with --start-from verify.")
    parser.add_argument("--disable-cog", action="store_true", help="Ablation: skip compile-options graph parsing/context.")
    parser.add_argument(
        "--disable-in-container-debugger",
        action="store_true",
        help="Ablation: stop after first verification failure instead of running in-container debugger recovery.",
    )
    parser.add_argument("--experiment-name", default=None, help="Name used to isolate ablation artifacts and image tags.")
    args = parser.parse_args()

    os.chdir(ROOT)
    if not args.no_env:
        load_env_file(resolve_input_path(args.env_file))

    task = load_task(resolve_input_path(args.tasks_file), args.index)
    repo_short_name = task["repo"].split("/")[-1]
    repo_root = resolve_input_path(args.repo_root)
    repo_path = ensure_repo(
        repo_root / repo_short_name,
        task["repo"],
        task["base_commit"],
        args.clone_if_missing,
    )

    issue = IssueInstance(task)
    experiment_name = derive_experiment_name(args)
    crafter = CXXCrafter(
        str(repo_path),
        issue,
        disable_cog=args.disable_cog,
        disable_in_container_debugger=args.disable_in_container_debugger,
        experiment_name=experiment_name,
    )
    if args.start_from == "verify":
        image_tag = args.image_tag or infer_existing_image_tag(issue.instance_id, issue.image_tag)
        result = crafter.run_from_existing_image(image_tag=image_tag)
    else:
        result = crafter.run_pipeline()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    if result.output_path:
        print(f"result_path: {result.output_path}")
    print(
        "summary:",
        json.dumps(
            {
                "instance_id": getattr(issue, "instance_id", None),
                "project_name": result.project_name,
                "artifact_name": result.artifact_name,
                "success": result.success,
                "final_status": result.final_status,
                "failure_category": result.failure_category,
                "output_path": result.output_path,
                "token_usage": result.token_usage,
                "estimated_cost": result.estimated_cost,
                "ablation": result.ablation,
            },
            ensure_ascii=False,
        ),
    )
    return 0 if result.success and result.final_status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
