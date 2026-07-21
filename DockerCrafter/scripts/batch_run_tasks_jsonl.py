import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_TASK_SCRIPT = ROOT / "scripts" / "run_task_from_jsonl.py"
DEFAULT_OUTPUT_DIR = ROOT / "batch_runs"
DEFAULT_SUMMARY_FILE = DEFAULT_OUTPUT_DIR / "batch_summary.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(description="Run tasks.jsonl concurrently with per-task timeout.")
    parser.add_argument("--tasks-file", default="tasks.jsonl")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None, help="Exclusive end index.")
    parser.add_argument("--indices", nargs="*", type=int, help="Explicit task indices to run.")
    parser.add_argument("--one-per-repo", action="store_true", help="Select only the first task for each repo in the chosen range.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--repo-root", default="data")
    parser.add_argument(
        "--isolate-repos",
        action="store_true",
        help="Clone each task into its own repo-root subdirectory to allow same-repo tasks to run concurrently.",
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--no-env", action="store_true")
    parser.add_argument("--clone-if-missing", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--summary-file", default=None)
    parser.add_argument("--quiet-child-logs", action="store_true")
    parser.add_argument("--disable-cog", action="store_true", help="Ablation: skip compile-options graph parsing/context.")
    parser.add_argument(
        "--disable-in-container-debugger",
        action="store_true",
        help="Ablation: stop after first verification failure instead of running in-container debugger recovery.",
    )
    parser.add_argument("--experiment-name", default=None, help="Name used to isolate ablation artifacts and image tags.")
    return parser.parse_args()


def load_tasks(tasks_file: Path):
    with tasks_file.open("r", encoding="utf-8") as f:
        return [normalize_task(json.loads(line)) for line in f if line.strip()]


def repo_url_to_name(repo_url: str) -> str:
    value = repo_url.strip()
    if value.startswith("https://github.com/"):
        value = value[len("https://github.com/") :]
    if value.startswith("git@github.com:"):
        value = value[len("git@github.com:") :]
    if value.endswith(".git"):
        value = value[:-4]
    return value.strip("/")


def normalize_task(task: dict):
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


def select_indices(args, total_count: int):
    if args.indices:
        indices = [index for index in args.indices if 0 <= index < total_count]
    else:
        end = total_count if args.end is None else min(args.end, total_count)
        start = max(0, args.start)
        indices = list(range(start, end))

    if not args.one_per_repo:
        return indices

    return indices


def dedupe_indices_by_repo(indices, tasks):
    seen_repos = set()
    selected = []
    for index in indices:
        repo_name = tasks[index].get("repo")
        if repo_name in seen_repos:
            continue
        seen_repos.add(repo_name)
        selected.append(index)
    return selected


def safe_name(value: str) -> str:
    return value.replace("/", "_")


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve_input_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return ROOT / path


def task_repo_root(args, artifact_name: str) -> str:
    if not args.isolate_repos:
        return args.repo_root
    return str(Path(args.repo_root) / artifact_name)


def build_command(args, index: int, artifact_name: str):
    cmd = [
        sys.executable,
        str(RUN_TASK_SCRIPT),
        "--tasks-file",
        args.tasks_file,
        "--index",
        str(index),
        "--repo-root",
        task_repo_root(args, artifact_name),
    ]
    if args.no_env:
        cmd.append("--no-env")
    else:
        cmd.extend(["--env-file", args.env_file])
    if args.clone_if_missing:
        cmd.append("--clone-if-missing")
    if args.disable_cog:
        cmd.append("--disable-cog")
    if args.disable_in_container_debugger:
        cmd.append("--disable-in-container-debugger")
    if args.experiment_name:
        cmd.extend(["--experiment-name", args.experiment_name])
    return cmd


def env_file_values(env_file: str) -> dict[str, str]:
    path = Path(env_file)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def image_namespace(args) -> str:
    if not args.no_env:
        value = env_file_values(args.env_file).get("CXXCRAFTER_IMAGE_NAMESPACE")
        if value:
            return value.strip().strip("/")
    return os.environ.get("CXXCRAFTER_IMAGE_NAMESPACE", "dongqa930").strip().strip("/")


def format_image_tag(args, name: str, tag: str) -> str:
    safe_name = str(name).replace("/", "_").lower()
    safe_tag = str(tag or "latest").replace("/", "_").lower()
    namespace = image_namespace(args)
    repository = f"{namespace}/{safe_name}" if namespace else safe_name
    return f"{repository}:{safe_tag}"


def expected_task_image_tags(args, task: dict, artifact_name: str) -> set[str]:
    repo_short_name = task.get("repo", "").split("/")[-1]
    pull_number = str(task.get("pull_number") or task.get("number") or artifact_name.rsplit("-", 1)[-1])
    tags = {format_image_tag(args, repo_short_name, pull_number)}
    experiment_name = derive_experiment_name(args)
    debug_name = f"ablation_{experiment_name}_{artifact_name}" if experiment_name else artifact_name
    tags.add(format_image_tag(args, debug_name, "debug-fixed"))
    return tags


def terminate_process_tree(process: subprocess.Popen, grace_seconds: float = 5.0) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        process.terminate()

    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception:
        process.kill()
    process.wait()


def parse_docker_created(value: str) -> float | None:
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def cleanup_timeout_containers(args, task: dict, artifact_name: str, started_at: int) -> dict[str, list[str]]:
    removed: list[str] = []
    failed: list[str] = []
    cutoff = started_at - 5

    for image_tag in sorted(expected_task_image_tags(args, task, artifact_name)):
        list_result = subprocess.run(
            ["docker", "ps", "-q", "--filter", f"ancestor={image_tag}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if list_result.returncode != 0:
            failed.append(f"{image_tag}: {list_result.stderr.strip() or 'docker ps failed'}")
            continue

        for container_id in [line.strip() for line in list_result.stdout.splitlines() if line.strip()]:
            inspect_result = subprocess.run(
                ["docker", "inspect", "-f", "{{.Created}}", container_id],
                capture_output=True,
                text=True,
                check=False,
            )
            if inspect_result.returncode != 0:
                failed.append(f"{container_id}: inspect failed")
                continue
            created_at = parse_docker_created(inspect_result.stdout.strip())
            if created_at is not None and created_at < cutoff:
                continue

            rm_result = subprocess.run(
                ["docker", "rm", "-f", container_id],
                capture_output=True,
                text=True,
                check=False,
            )
            if rm_result.returncode == 0:
                removed.append(container_id)
            else:
                failed.append(f"{container_id}: {rm_result.stderr.strip() or 'docker rm failed'}")

    return {"removed": removed, "failed": failed}


def derive_experiment_name(args) -> str | None:
    if args.experiment_name:
        return args.experiment_name
    if args.disable_cog and args.disable_in_container_debugger:
        return "no_cog_no_debug"
    if args.disable_cog:
        return "no_cog"
    if args.disable_in_container_debugger:
        return "no_debug"
    return None


def pipeline_result_path(args, artifact_name: str) -> Path:
    experiment_name = derive_experiment_name(args)
    if experiment_name:
        return ROOT / "pipeline_results" / "ablation" / experiment_name / f"{artifact_name}.json"
    return ROOT / "pipeline_results" / f"{artifact_name}.json"


def resolve_batch_paths(args) -> tuple[Path, Path]:
    experiment_name = derive_experiment_name(args)
    if args.output_dir is None:
        if experiment_name:
            output_dir = ROOT / "batch_runs" / "ablation" / experiment_name
        else:
            output_dir = DEFAULT_OUTPUT_DIR
    else:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir

    if args.summary_file is None:
        if experiment_name:
            summary_file = output_dir / "summary.jsonl"
        else:
            summary_file = DEFAULT_SUMMARY_FILE
    else:
        summary_file = Path(args.summary_file)
        if not summary_file.is_absolute():
            summary_file = ROOT / summary_file

    return output_dir, summary_file


def run_one_task(args, index: int, task: dict, output_dir: Path, summary_lock: threading.Lock, summary_file: Path):
    instance_id = task.get("instance_id") or f"task-{index}"
    repo_name = task.get("repo", "")
    artifact_name = safe_name(instance_id)
    task_output_dir = output_dir / artifact_name
    task_output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = task_output_dir / "stdout.log"
    stderr_path = task_output_dir / "stderr.log"

    cmd = build_command(args, index, artifact_name)
    started_at = int(time.time())
    status = "unknown"
    return_code = None
    error = None
    parsed_summary = None
    timeout_cleanup = {"removed": [], "failed": []}
    console_lock = summary_lock

    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            stdout_lines = []
            stderr_lines = []

            def forward_stream(stream, sink, collector, label):
                nonlocal parsed_summary
                for line in iter(stream.readline, ""):
                    sink.write(line)
                    sink.flush()
                    collector.append(line)
                    if not args.quiet_child_logs:
                        with console_lock:
                            print(f"[{artifact_name}][{label}] {line.rstrip()}", flush=True)
                    if label == "stdout" and line.startswith("summary:"):
                        try:
                            parsed_summary = json.loads(line[len("summary:"):].strip())
                        except json.JSONDecodeError:
                            pass
                stream.close()

            stdout_thread = threading.Thread(
                target=forward_stream,
                args=(process.stdout, stdout_file, stdout_lines, "stdout"),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=forward_stream,
                args=(process.stderr, stderr_file, stderr_lines, "stderr"),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            try:
                return_code = process.wait(timeout=args.timeout_seconds)
            except subprocess.TimeoutExpired:
                terminate_process_tree(process)
                timeout_cleanup = cleanup_timeout_containers(args, task, artifact_name, started_at)
                status = "timeout"
                error = f"Timed out after {args.timeout_seconds} seconds"
                return_code = None
            stdout_thread.join(timeout=5)
            stderr_thread.join(timeout=5)
            if status != "timeout":
                status = "success" if return_code == 0 else "failed"
        except Exception as exc:
            status = "error"
            error = str(exc)
            return_code = None
        finally:
            stdout_file.flush()
            stderr_file.flush()

    if status == "timeout" and parsed_summary is None:
        parsed_summary = {
            "instance_id": instance_id,
            "project_name": task.get("repo", "").split("/")[-1] if task.get("repo") else None,
            "artifact_name": artifact_name,
            "success": False,
            "final_status": "timeout",
            "failure_category": "timeout",
            "token_usage": {},
            "estimated_cost": {},
        }

    if status == "failed" and parsed_summary is None:
        pipeline_path = pipeline_result_path(args, artifact_name)
        if pipeline_path.exists():
            try:
                parsed_summary = json.loads(pipeline_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parsed_summary = None

    if parsed_summary is None:
        parsed_summary = {}

    token_usage = parsed_summary.get("token_usage") or {}
    estimated_cost = parsed_summary.get("estimated_cost") or {}
    final_status = parsed_summary.get("final_status")
    if final_status == "success":
        status = "success"
    elif final_status and status not in {"timeout", "error"}:
        status = "failed"

    finished_at = int(time.time())
    record = {
        "index": index,
        "instance_id": instance_id,
        "repo": repo_name,
        "artifact_name": artifact_name,
        "status": status,
        "return_code": return_code,
        "error": error,
        "timeout_seconds": args.timeout_seconds,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": finished_at - started_at,
        "stdout_path": display_path(stdout_path),
        "stderr_path": display_path(stderr_path),
        "final_status": final_status,
        "failure_category": parsed_summary.get("failure_category"),
        "output_path": parsed_summary.get("output_path"),
        "token_usage": token_usage,
        "estimated_cost": estimated_cost,
        "ablation": parsed_summary.get("ablation") or {},
        "timeout_cleanup": timeout_cleanup if status == "timeout" else {},
    }

    with summary_lock:
        existing_records = []
        if summary_file.exists():
            with summary_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if parsed.get("instance_id") != instance_id:
                        existing_records.append(parsed)
        existing_records.append(record)
        with summary_file.open("w", encoding="utf-8") as f:
            for item in existing_records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return record


def main():
    args = parse_args()
    tasks_file = resolve_input_path(args.tasks_file)
    args.tasks_file = str(tasks_file)
    output_dir, summary_file = resolve_batch_paths(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(tasks_file)
    indices = select_indices(args, len(tasks))
    if args.one_per_repo:
        indices = dedupe_indices_by_repo(indices, tasks)
    if not indices:
        print("No tasks selected.")
        return 0

    summary_lock = threading.Lock()
    futures = []
    results = []

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        for index in indices:
            futures.append(
                executor.submit(
                    run_one_task,
                    args,
                    index,
                    tasks[index],
                    output_dir,
                    summary_lock,
                    summary_file,
                )
            )

        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            print(
                record["index"],
                record["instance_id"],
                record["status"],
                record["duration_seconds"],
                record.get("estimated_cost", {}).get("total_cost"),
                record["stdout_path"],
            )

    success_count = sum(1 for item in results if item["status"] == "success")
    print(f"Completed {len(results)} tasks, {success_count} succeeded. Summary: {summary_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
