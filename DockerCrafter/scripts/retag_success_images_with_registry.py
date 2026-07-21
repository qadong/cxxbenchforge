import argparse
import json
import re
import subprocess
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


def standard_tag(task: dict[str, Any], namespace: str) -> str:
    repo = task.get("repo") or ""
    pull_number = task.get("pull_number")
    if pull_number is None:
        pull_number = str(task.get("instance_id") or "").rsplit("-", 1)[-1]
    return f"{namespace}/{safe_repo_name(repo)}:{pull_number}"


def prefixed_tag(image_tag: str, registry: str) -> str:
    return f"{registry.rstrip('/')}/{image_tag}"


def image_exists(image_tag: str) -> bool:
    completed = subprocess.run(
        ["docker", "image", "inspect", image_tag],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def run(cmd: list[str], *, dry_run: bool) -> int:
    printable = " ".join(cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return 0
    print(f"[run] {printable}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retag successful images with a registry prefix."
    )
    parser.add_argument("--tasks-file", default="batch_runs/build_success_52_tasks.jsonl")
    parser.add_argument("--namespace", default="dongqa930")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--apply", action="store_true", help="Actually docker tag. Default is dry-run.")
    parser.add_argument("--skip-missing-local", action="store_true")
    parser.add_argument("--manifest", default="batch_runs/retagged_success_images_with_registry.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dry_run = not args.apply
    tasks = load_jsonl(ROOT / args.tasks_file)

    records: list[dict[str, Any]] = []
    failures = 0
    for task in tasks:
        instance_id = task.get("instance_id")
        source = standard_tag(task, args.namespace)
        target = prefixed_tag(source, args.registry)
        record = {
            "instance_id": instance_id,
            "source_image": source,
            "target_image": target,
            "status": "pending",
        }

        if not dry_run and not image_exists(source):
            record["status"] = "missing_local_image"
            if args.skip_missing_local:
                records.append(record)
                print(f"[skip] missing local image: {source}")
                continue
            failures += 1
            records.append(record)
            print(f"[missing] local image not found: {source}")
            continue

        rc = run(["docker", "tag", source, target], dry_run=dry_run)
        if rc == 0:
            record["status"] = "dry_run" if dry_run else "tagged"
        else:
            record["status"] = "failed"
            record["error"] = f"docker tag failed with {rc}"
            failures += 1
        records.append(record)

    manifest = ROOT / args.manifest
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"total: {len(records)}")
    print(f"failed: {failures}")
    print(f"manifest: {manifest.relative_to(ROOT)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
