import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                records.append(parsed)
    return records


def safe_repo_name(repo: str) -> str:
    short_name = repo.split("/")[-1].lower()
    short_name = re.sub(r"[^a-z0-9._-]+", "-", short_name)
    short_name = re.sub(r"-+", "-", short_name).strip("-._")
    if not short_name:
        raise ValueError(f"cannot derive docker repo name from {repo!r}")
    return short_name


def docker_target_tag(task: dict[str, Any], namespace: str) -> str:
    repo = task.get("repo") or ""
    pull_number = task.get("pull_number")
    if pull_number is None:
        instance_id = str(task.get("instance_id") or "")
        pull_number = instance_id.rsplit("-", 1)[-1]
    return f"{namespace}/{safe_repo_name(repo)}:{pull_number}"


def docker_registry_ref(image_tag: str) -> str:
    if image_tag.startswith("docker.io/"):
        return image_tag
    return f"docker.io/{image_tag}"


def skopeo_docker_daemon_ref(image_tag: str) -> str:
    return f"docker-daemon:{image_tag}"


def skopeo_docker_ref(image_tag: str) -> str:
    return f"docker://{docker_registry_ref(image_tag)}"


def walk_values(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_values(item)
    else:
        yield value


def find_debugger_committed_tag(pipeline: dict[str, Any]) -> str | None:
    phases = pipeline.get("phases") or []
    for phase in phases:
        if phase.get("name") != "verification_debugger" or phase.get("success") is not True:
            continue
        for value in walk_values(phase.get("details") or {}):
            if isinstance(value, str) and value.startswith("dongqa930/") and value.endswith(":debug-fixed"):
                return value
    for value in walk_values(pipeline.get("final_details")):
        if isinstance(value, str) and value.startswith("dongqa930/") and value.endswith(":debug-fixed"):
            return value
    return None


def find_base_image_tag(pipeline: dict[str, Any]) -> str | None:
    candidates: list[str] = []
    for value in walk_values(pipeline):
        if not isinstance(value, str):
            continue
        if not value.startswith("dongqa930/"):
            continue
        if value.endswith(":debug-fixed"):
            continue
        if ":" not in value:
            continue
        candidates.append(value)
    return candidates[0] if candidates else None


def _success_record_source_tag(success_record: dict[str, Any] | None) -> str | None:
    if not success_record:
        return None
    for key in ("committed_image_tag", "image_tag", "reproduction_image_tag"):
        value = success_record.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def source_image_tag(instance_id: str, success_record: dict[str, Any] | None = None) -> tuple[str | None, str]:
    pipeline_path = ROOT / "pipeline_results" / f"{instance_id}.json"
    if not pipeline_path.exists():
        fallback = _success_record_source_tag(success_record)
        return (fallback, "build_success_record") if fallback else (None, "missing_pipeline_result")
    pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
    if not (pipeline.get("success") is True and pipeline.get("final_status") == "success"):
        fallback = _success_record_source_tag(success_record)
        return (fallback, "build_success_record") if fallback else (None, "pipeline_not_success")

    debug_tag = find_debugger_committed_tag(pipeline)
    if debug_tag:
        return debug_tag, "debugger_committed"

    base_tag = find_base_image_tag(pipeline)
    if base_tag:
        return base_tag, "base_image"
    fallback = _success_record_source_tag(success_record)
    return (fallback, "build_success_record") if fallback else (None, "missing_image_tag")


def run_command(cmd: list[str], *, dry_run: bool) -> int:
    printable = " ".join(cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return 0
    print(f"[run] {printable}", flush=True)
    completed = subprocess.run(cmd, cwd=str(ROOT))
    return completed.returncode


def image_exists(image_tag: str) -> bool:
    completed = subprocess.run(
        ["docker", "image", "inspect", image_tag],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push successful CXXCrafter images to Docker Hub."
    )
    parser.add_argument("--tasks-file", default="batch_runs/build_success_52_tasks.jsonl")
    parser.add_argument("--success-file", default="build_success.jsonl")
    parser.add_argument("--namespace", default="dongqa930")
    parser.add_argument("--manifest", default="batch_runs/pushed_success_images.jsonl")
    parser.add_argument("--push", action="store_true", help="Actually push images. Default is dry-run.")
    parser.add_argument(
        "--method",
        choices=["skopeo", "docker"],
        default="skopeo",
        help="Push method. skopeo copies docker-daemon:<source> directly to docker://docker.io/<target> without retagging locally.",
    )
    parser.add_argument("--skip-missing-local", action="store_true", help="Skip local images that are not present.")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dry_run = not args.push
    tasks = load_jsonl(ROOT / args.tasks_file)
    success_records = {
        (record.get("instance_id") or record.get("artifact_name")): record
        for record in load_jsonl(ROOT / args.success_file)
        if record.get("success") is True and record.get("final_status") == "success"
    }
    if args.limit is not None:
        tasks = tasks[: args.limit]

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for task in tasks:
        instance_id = task.get("instance_id")
        if not instance_id:
            continue
        source_tag, source_kind = source_image_tag(instance_id, success_records.get(instance_id))
        target_tag = docker_target_tag(task, args.namespace)
        record = {
            "instance_id": instance_id,
            "repo": task.get("repo"),
            "pull_number": task.get("pull_number"),
            "source_image": source_tag,
            "source_kind": source_kind,
            "target_image": target_tag,
            "status": "pending",
        }

        if not source_tag:
            record["status"] = "failed"
            record["error"] = source_kind
            failures.append(record)
            records.append(record)
            print(f"[missing] {instance_id}: {source_kind}", file=sys.stderr)
            continue

        if not dry_run and not image_exists(source_tag):
            record["status"] = "missing_local_image"
            if args.skip_missing_local:
                records.append(record)
                print(f"[skip] {instance_id}: local image not found: {source_tag}", file=sys.stderr)
                continue
            failures.append(record)
            records.append(record)
            print(f"[missing-local] {instance_id}: {source_tag}", file=sys.stderr)
            continue

        if args.method == "skopeo":
            copy_cmd = [
                "skopeo",
                "copy",
                skopeo_docker_daemon_ref(source_tag),
                skopeo_docker_ref(target_tag),
            ]
            rc = run_command(copy_cmd, dry_run=dry_run)
            if rc != 0:
                record["status"] = "failed"
                record["error"] = f"skopeo copy failed with {rc}"
                failures.append(record)
            else:
                record["status"] = "dry_run" if dry_run else "pushed"
            records.append(record)
            continue

        if source_tag != target_tag:
            rc = run_command(["docker", "tag", source_tag, target_tag], dry_run=dry_run)
            if rc != 0:
                record["status"] = "failed"
                record["error"] = f"docker tag failed with {rc}"
                failures.append(record)
                records.append(record)
                continue
        else:
            print(f"[same-tag] {target_tag}")

        rc = run_command(["docker", "push", target_tag], dry_run=dry_run)
        if rc != 0:
            record["status"] = "failed"
            record["error"] = f"docker push failed with {rc}"
            failures.append(record)
        else:
            record["status"] = "dry_run" if dry_run else "pushed"
        records.append(record)

    manifest_path = ROOT / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"total: {len(records)}")
    print(f"failed: {len(failures)}")
    print(f"manifest: {manifest_path.relative_to(ROOT)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
