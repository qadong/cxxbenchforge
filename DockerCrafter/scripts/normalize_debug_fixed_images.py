import argparse
import json
import re
import subprocess
from dataclasses import dataclass


@dataclass
class ImageMapping:
    source: str
    target: str
    image_id: str


def run(cmd: list[str], *, dry_run: bool = False) -> int:
    printable = " ".join(cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return 0
    print(f"[run] {printable}", flush=True)
    return subprocess.run(cmd).returncode


def parse_mapping(repository: str, tag: str, image_id: str, namespace: str) -> ImageMapping | None:
    if tag != "debug-fixed":
        return None
    prefix = f"{namespace}/"
    if not repository.startswith(prefix):
        return None
    artifact = repository[len(prefix) :]
    match = re.match(r"^.+__(?P<repo>.+)-(?P<pull>\d+)$", artifact)
    if not match:
        return None
    repo = match.group("repo").lower()
    pull = match.group("pull")
    target = f"{namespace}/{repo}:{pull}"
    source = f"{repository}:{tag}"
    return ImageMapping(source=source, target=target, image_id=image_id)


def docker_debug_fixed_images(namespace: str) -> list[ImageMapping]:
    completed = subprocess.run(
        ["docker", "images", "--format", "{{json .}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    mappings: list[ImageMapping] = []
    seen: set[tuple[str, str]] = set()
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mapping = parse_mapping(
            row.get("Repository", ""),
            row.get("Tag", ""),
            row.get("ID", ""),
            namespace,
        )
        if mapping is None:
            continue
        key = (mapping.source, mapping.target)
        if key in seen:
            continue
        seen.add(key)
        mappings.append(mapping)
    mappings.sort(key=lambda item: item.source)
    return mappings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize local dongqa930/*:debug-fixed image tags to dongqa930/<repo>:<pull>."
    )
    parser.add_argument("--namespace", default="dongqa930")
    parser.add_argument("--apply", action="store_true", help="Actually tag images. Default is dry-run.")
    parser.add_argument(
        "--remove-source-tag",
        action="store_true",
        help="After tagging, remove the old source :debug-fixed tag.",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dry_run = not args.apply
    mappings = docker_debug_fixed_images(args.namespace)
    if args.limit is not None:
        mappings = mappings[: args.limit]

    failures = 0
    for mapping in mappings:
        print(f"{mapping.source} -> {mapping.target} ({mapping.image_id})")
        rc = run(["docker", "tag", mapping.source, mapping.target], dry_run=dry_run)
        if rc != 0:
            failures += 1
            continue
        if args.remove_source_tag:
            rc = run(["docker", "rmi", mapping.source], dry_run=dry_run)
            if rc != 0:
                failures += 1

    print(f"total_debug_fixed: {len(mappings)}")
    print(f"failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
