#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
TOKEN_ENV_CANDIDATES = ("GITHUB_TOKEN", "GH_TOKEN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill missing created_at fields from GitHub PR metadata.")
    parser.add_argument("--input-file", default="build_success.jsonl")
    parser.add_argument("--output-file", default=None, help="Default: overwrite --input-file unless --dry-run.")
    parser.add_argument("--failures-file", default="batch_runs/created_at_backfill_failures.jsonl")
    parser.add_argument(
        "--token-env",
        default=None,
        help="Token env var to use. Default: first set var among GITHUB_TOKEN, GH_TOKEN.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing created_at too.")
    return parser.parse_args()


def load_env_file() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def repo_from_row(row: dict[str, Any]) -> str | None:
    repo = row.get("repo")
    if repo:
        return str(repo).strip()
    repo_url = str(row.get("repo_url") or "").strip()
    marker = "github.com/"
    if marker not in repo_url:
        return None
    repo = repo_url.split(marker, 1)[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    return repo.strip("/") or None


def token_from_env(token_env: str | None) -> tuple[str | None, str | None]:
    if token_env:
        token = os.getenv(token_env)
        return (token, token_env) if token else (None, None)
    for candidate in TOKEN_ENV_CANDIDATES:
        token = os.getenv(candidate)
        if token:
            return token, candidate
    return None, None


def github_get_json(session: requests.Session, url: str, token: str | None, retries: int) -> dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "auto-swebench-cxx-created-at-backfill",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_error: Exception | None = None
    for attempt in range(max(0, retries) + 1):
        try:
            response = session.get(url, headers=headers, timeout=30)
            if response.status_code >= 400:
                body = response.text[:500].replace("\n", " ")
                raise RuntimeError(f"HTTP {response.status_code}: {body}")
            return dict(response.json())
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.0 + attempt)
                continue
            break
    raise RuntimeError(str(last_error))


def fetch_pr_created_at(session: requests.Session, repo: str, pull_number: int, token: str | None, retries: int) -> str:
    url = f"https://api.github.com/repos/{repo}/pulls/{pull_number}"
    payload = github_get_json(session, url, token, retries)
    created_at = payload.get("created_at")
    if not created_at:
        raise RuntimeError(f"GitHub response has no created_at for {repo}#{pull_number}")
    return str(created_at)


def main() -> int:
    args = parse_args()
    load_env_file()

    input_path = ROOT / args.input_file
    output_path = ROOT / (args.output_file or args.input_file)
    failures_path = ROOT / args.failures_file
    token, token_env = token_from_env(args.token_env)

    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    failures: list[dict[str, Any]] = []
    updated = 0
    checked = 0
    session = requests.Session()

    for row in rows:
        if row.get("created_at") and not args.overwrite:
            continue
        repo = repo_from_row(row)
        pull_number = row.get("pull_number")
        if not repo or pull_number in (None, ""):
            failures.append(
                {
                    "instance_id": row.get("instance_id"),
                    "reason": "missing repo or pull_number",
                    "repo": repo,
                    "pull_number": pull_number,
                }
            )
            continue
        if args.limit is not None and checked >= args.limit:
            break
        checked += 1
        try:
            created_at = fetch_pr_created_at(session, repo, int(pull_number), token, args.retries)
        except (RuntimeError, ValueError) as exc:
            failures.append(
                {
                    "instance_id": row.get("instance_id"),
                    "repo": repo,
                    "pull_number": pull_number,
                    "reason": str(exc),
                }
            )
            continue
        if row.get("created_at") != created_at:
            row["created_at"] = created_at
            updated += 1
        time.sleep(max(0.0, args.sleep_seconds))

    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in failures),
        encoding="utf-8",
    )

    if not args.dry_run:
        if output_path == input_path:
            backup_path = input_path.with_name(input_path.name + ".bak_before_created_at_backfill")
            if not backup_path.exists():
                shutil.copy2(input_path, backup_path)
        output_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "input_file": str(input_path.relative_to(ROOT)),
                "output_file": str(output_path.relative_to(ROOT)),
                "dry_run": args.dry_run,
                "rows": len(rows),
                "github_requests": checked,
                "updated_rows": updated,
                "failures": len(failures),
                "failures_file": str(failures_path.relative_to(ROOT)),
                "used_token": bool(token),
                "token_env": token_env,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
