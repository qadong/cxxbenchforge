import argparse
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find tasks from repos that already have at least one successful build."
    )
    parser.add_argument("--tasks-file", default="tasks.jsonl")
    parser.add_argument("--success-file", default="build_success.jsonl")
    parser.add_argument("--output", default="batch_runs/tasks_from_success_repos.jsonl")
    parser.add_argument("--indices-output", default="batch_runs/tasks_from_success_repos.indices")
    parser.add_argument(
        "--include-success",
        action="store_true",
        help="Include instances that are already in build_success.jsonl.",
    )
    parser.add_argument(
        "--one-per-repo",
        action="store_true",
        help="Emit only the first not-yet-successful task per successful repo.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = load_jsonl(ROOT / args.tasks_file)
    successes = load_jsonl(ROOT / args.success_file)

    task_by_instance = {
        task.get("instance_id"): (index, task)
        for index, task in enumerate(tasks)
        if task.get("instance_id")
    }
    successful_instances = {
        record.get("instance_id") or record.get("artifact_name")
        for record in successes
        if record.get("success") is True and record.get("final_status") == "success"
    }
    successful_instances = {instance for instance in successful_instances if instance}

    successful_repos = set()
    missing_success_instances = []
    for instance_id in sorted(successful_instances):
        matched = task_by_instance.get(instance_id)
        if not matched:
            missing_success_instances.append(instance_id)
            continue
        _, task = matched
        repo = task.get("repo")
        if repo:
            successful_repos.add(repo)

    selected = []
    seen_repos = set()
    for index, task in enumerate(tasks):
        repo = task.get("repo")
        instance_id = task.get("instance_id")
        if repo not in successful_repos:
            continue
        if not args.include_success and instance_id in successful_instances:
            continue
        if args.one_per_repo and repo in seen_repos:
            continue
        seen_repos.add(repo)
        selected.append(
            {
                "index": index,
                "instance_id": instance_id,
                "repo": repo,
                "base_commit": task.get("base_commit"),
                "created_at": task.get("created_at"),
                "source_success_repo": repo,
            }
        )

    by_repo = defaultdict(int)
    for item in selected:
        by_repo[item["repo"]] += 1

    output_path = ROOT / args.output
    indices_path = ROOT / args.indices_output
    write_jsonl(output_path, selected)
    indices_path.parent.mkdir(parents=True, exist_ok=True)
    indices_path.write_text(" ".join(str(item["index"]) for item in selected) + "\n", encoding="utf-8")

    print(f"successful_instances: {len(successful_instances)}")
    print(f"successful_repos: {len(successful_repos)}")
    print(f"selected_tasks: {len(selected)}")
    print(f"output: {output_path.relative_to(ROOT)}")
    print(f"indices_output: {indices_path.relative_to(ROOT)}")
    if missing_success_instances:
        print(f"missing_success_instances_in_tasks: {len(missing_success_instances)}")
    for repo, count in sorted(by_repo.items()):
        print(f"{repo}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
