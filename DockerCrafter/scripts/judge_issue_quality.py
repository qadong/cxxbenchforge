#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import get_model_price_per_million
from llm.bot import create_bot


SYSTEM_PROMPT = """You are a strict SWE-bench C/C++ issue quality judge.

Your job is to decide whether an instance is usable for benchmark construction.
Reject the instance if ANY required criterion fails.

Required criteria:
1. clear_issue_description:
   The problem statement must describe a bug, regression, missing behavior, expected behavior, or new feature request clearly enough to understand what behavior should change.
   Reproduction steps are helpful but NOT required.
   Vague release-note style statements, short PR titles, or "Added X" without behavioral context are not enough.

2. test_patch_related:
   The test patch must be related to the issue description. It should add, modify, or select tests that exercise the described bug/feature behavior.
   It can be a build/test harness change only if that harness directly enables testing the described behavior.

3. golden_patch_has_code_change:
   The golden patch must include actual production/source code changes, not only docs, tests, metadata, formatting, CI, examples, generated snapshots, or comments.

Output exactly one JSON object and nothing else:
{
  "passes": true,
  "criteria": {
    "clear_issue_description": true,
    "test_patch_related": true,
    "golden_patch_has_code_change": true
  },
  "reject_reasons": [],
  "explanation": "short concrete reason"
}

Examples:

Example A:
problem_statement: "Added normalization with Unicode case folding"
golden_patch: modifies sentencepiece normalizer implementation
test_patch: adds normalization tests
Output:
{
  "passes": false,
  "criteria": {
    "clear_issue_description": false,
    "test_patch_related": true,
    "golden_patch_has_code_change": true
  },
  "reject_reasons": ["issue description is too vague; it does not state the behavior, bug, or expected outcome"],
  "explanation": "The patches may be meaningful, but the issue text is only a vague change summary."
}

Example B:
problem_statement: "Parser crashes when reading an empty object after a comment. Expected behavior: comments are skipped and parsing succeeds."
golden_patch: modifies parser source files
test_patch: adds a parser test for an empty object after a comment
Output:
{
  "passes": true,
  "criteria": {
    "clear_issue_description": true,
    "test_patch_related": true,
    "golden_patch_has_code_change": true
  },
  "reject_reasons": [],
  "explanation": "The issue describes behavior, the test exercises that behavior, and the fix changes parser code."
}

Example C:
problem_statement: "Add support for the Foo protocol. Current protocol negotiation rejects Foo devices; expected behavior is successful negotiation and message decoding."
golden_patch: modifies protocol implementation
test_patch: only changes README screenshots
Output:
{
  "passes": false,
  "criteria": {
    "clear_issue_description": true,
    "test_patch_related": false,
    "golden_patch_has_code_change": true
  },
  "reject_reasons": ["test patch does not test or enable testing the described protocol behavior"],
  "explanation": "The issue and fix are code-related, but the test patch is unrelated documentation."
}

Example D:
problem_statement: "The documentation says option X defaults to false, but it actually defaults to true."
golden_patch: modifies only README.md
test_patch: modifies only README tests
Output:
{
  "passes": false,
  "criteria": {
    "clear_issue_description": true,
    "test_patch_related": true,
    "golden_patch_has_code_change": false
  },
  "reject_reasons": ["golden patch has no production/source code change"],
  "explanation": "This may be a valid documentation issue, but it is not usable for code-level repair."
}
"""


USER_TEMPLATE = """Judge this instance against the three required criteria.

Instance:
- instance_id: {instance_id}
- repo: {repo}
- base_commit: {base_commit}

Problem statement:
```text
{problem_statement}
```

Golden patch:
```diff
{golden_patch}
```

Test patch:
```diff
{test_patch}
```

Return exactly one JSON object.
"""


CODE_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".ipp",
    ".inl",
    ".m",
    ".mm",
    ".rs",
    ".go",
    ".py",
    ".java",
    ".js",
    ".ts",
    ".cs",
    ".swift",
    ".kt",
    ".scala",
    ".cmake",
}

CODE_FILENAMES = {
    "CMakeLists.txt",
    "Makefile",
    "configure.ac",
    "meson.build",
    "BUILD",
    "BUILD.bazel",
    "WORKSPACE",
    "WORKSPACE.bazel",
}

NON_CODE_DIR_HINTS = {
    "doc",
    "docs",
    "documentation",
    "example",
    "examples",
    "test",
    "tests",
    "testing",
    ".github",
    "ci",
}

NON_CODE_EXTENSIONS = {
    ".md",
    ".rst",
    ".txt",
    ".adoc",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
    ".ini",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge issue/test/fix quality with a single LLM call per task.")
    parser.add_argument("--tasks-file", default="tasks.jsonl")
    parser.add_argument(
        "--task-source-file",
        default="tasks.jsonl",
        help="Original task JSONL used to backfill problem_statement/patch/test_patch by instance_id.",
    )
    parser.add_argument("--output-file", default="batch_runs/issue_quality_judgments.jsonl")
    parser.add_argument("--indices", nargs="*", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-problem-chars", type=int, default=12000)
    parser.add_argument("--max-patch-chars", type=int, default=22000)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--save-prompts-dir", default=None)
    return parser.parse_args()


def iter_tasks(tasks_file: Path, args: argparse.Namespace):
    selected = set(args.indices) if args.indices else None
    emitted = 0
    with tasks_file.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if selected is not None:
                if index not in selected:
                    continue
            else:
                if index < args.start:
                    continue
                if args.end is not None and index >= args.end:
                    break
            task = json.loads(line)
            yield index, task
            emitted += 1
            if args.limit is not None and emitted >= args.limit:
                break


_TASK_SOURCE_CACHE: dict[str, dict[str, Any]] | None = None


def load_task_source_map(task_source_file: Path) -> dict[str, dict[str, Any]]:
    global _TASK_SOURCE_CACHE
    if _TASK_SOURCE_CACHE is not None:
        return _TASK_SOURCE_CACHE
    source: dict[str, dict[str, Any]] = {}
    if task_source_file.exists():
        with task_source_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    task = json.loads(line)
                except json.JSONDecodeError:
                    continue
                instance_id = task.get("instance_id")
                if instance_id:
                    source[instance_id] = task
    _TASK_SOURCE_CACHE = source
    return source


def merge_missing_fields_from_source(task: dict[str, Any], source: dict[str, dict[str, Any]]) -> dict[str, Any]:
    instance_id = task.get("instance_id")
    source_task = source.get(instance_id) if instance_id else None
    if not source_task:
        return task
    merged = dict(source_task)
    merged.update({key: value for key, value in task.items() if value not in (None, "")})
    for canonical, aliases in {
        "problem_statement": ("issue_description",),
        "patch": ("golden_patch",),
        "base_commit": ("issue_base_commit",),
    }.items():
        if not merged.get(canonical):
            for alias in aliases:
                if task.get(alias):
                    merged[canonical] = task[alias]
                    break
    for key in ("repo", "base_commit", "problem_statement", "patch", "test_patch"):
        if not merged.get(key) and source_task.get(key):
            merged[key] = source_task[key]
    return merged


def truncate_middle(text: str | None, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    return (
        text[:keep]
        + f"\n\n... [TRUNCATED {len(text) - max_chars} CHARS FROM THE MIDDLE] ...\n\n"
        + text[-keep:]
    )


def extract_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def patch_changed_files(patch: str | None) -> list[str]:
    files: list[str] = []
    for line in (patch or "").splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        path = parts[3]
        if path.startswith("b/"):
            path = path[2:]
        if path != "/dev/null":
            files.append(path)
    return files


def is_code_path(path: str) -> bool:
    p = Path(path)
    if p.name in CODE_FILENAMES:
        return True
    if p.suffix in CODE_EXTENSIONS:
        return True
    if p.suffix in NON_CODE_EXTENSIONS:
        return False
    parts = {part.lower() for part in p.parts}
    if parts & NON_CODE_DIR_HINTS:
        return False
    return False


def patch_stats(patch: str | None) -> dict[str, Any]:
    files = patch_changed_files(patch)
    code_files = [path for path in files if is_code_path(path)]
    return {
        "files_changed": files,
        "code_files_changed": code_files,
        "has_code_change": bool(code_files),
    }


def normalize_task_schema(task: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(task)
    if not normalized.get("problem_statement") and normalized.get("issue_description"):
        normalized["problem_statement"] = normalized.get("issue_description")
    if not normalized.get("patch") and normalized.get("golden_patch"):
        normalized["patch"] = normalized.get("golden_patch")
    if not normalized.get("repo") and normalized.get("repo_url"):
        repo = repo_from_url(str(normalized.get("repo_url") or ""))
        if repo:
            normalized["repo"] = repo
    if not normalized.get("base_commit") and normalized.get("issue_base_commit"):
        normalized["base_commit"] = normalized.get("issue_base_commit")
    return normalized


def repo_from_url(repo_url: str) -> str | None:
    repo_url = repo_url.strip()
    match = re.search(r"github\.com[:/](?P<owner>[^/]+)/(?P<repo>[^/.]+)(?:\.git)?", repo_url)
    if not match:
        return None
    return f"{match.group('owner')}/{match.group('repo')}"


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = get_model_price_per_million()
    return (input_tokens / 1_000_000 * input_price) + (output_tokens / 1_000_000 * output_price)


def load_existing_instance_ids(output_file: Path) -> set[str]:
    if not output_file.exists():
        return set()
    ids: set[str] = set()
    with output_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            instance_id = payload.get("instance_id")
            if instance_id:
                ids.add(instance_id)
    return ids


def normalize_judgment(raw: dict[str, Any]) -> dict[str, Any]:
    criteria = raw.get("criteria") if isinstance(raw.get("criteria"), dict) else {}
    normalized_criteria = {
        "clear_issue_description": bool(criteria.get("clear_issue_description")),
        "test_patch_related": bool(criteria.get("test_patch_related")),
        "golden_patch_has_code_change": bool(criteria.get("golden_patch_has_code_change")),
    }
    reject_reasons = raw.get("reject_reasons")
    if not isinstance(reject_reasons, list):
        reject_reasons = []
    return {
        "passes": bool(raw.get("passes")) and all(normalized_criteria.values()),
        "criteria": normalized_criteria,
        "reject_reasons": [str(reason) for reason in reject_reasons],
        "explanation": str(raw.get("explanation") or ""),
    }


def judge_task(index: int, task: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    task_source = load_task_source_map(ROOT / args.task_source_file)
    task = normalize_task_schema(merge_missing_fields_from_source(task, task_source))
    instance_id = task.get("instance_id", f"index-{index}")
    golden_stats = patch_stats(task.get("patch"))
    test_stats = patch_stats(task.get("test_patch"))
    user_prompt = USER_TEMPLATE.format(
        instance_id=instance_id,
        repo=task.get("repo", ""),
        base_commit=task.get("base_commit", ""),
        problem_statement=truncate_middle(task.get("problem_statement", ""), args.max_problem_chars),
        golden_patch=truncate_middle(task.get("patch", ""), args.max_patch_chars),
        test_patch=truncate_middle(task.get("test_patch", ""), args.max_patch_chars),
    )

    if args.save_prompts_dir:
        prompt_dir = ROOT / args.save_prompts_dir / str(instance_id)
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / "issue_quality_system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
        (prompt_dir / "issue_quality_user_prompt.txt").write_text(user_prompt, encoding="utf-8")

    bot = create_bot(SYSTEM_PROMPT, purpose="issue_quality_judge", default_provider="openai", default_model="gpt-4o")
    if args.model:
        bot.model = args.model
    response = bot.inference(user_prompt)
    raw = extract_json_object(response)
    judgment = normalize_judgment(raw)

    deterministic_reasons: list[str] = []
    if not golden_stats["has_code_change"]:
        deterministic_reasons.append("golden patch has no detected production/source code file change")
        judgment["criteria"]["golden_patch_has_code_change"] = False
    if not task.get("test_patch"):
        deterministic_reasons.append("test patch is empty")
        judgment["criteria"]["test_patch_related"] = False
    if not task.get("patch"):
        deterministic_reasons.append("golden patch is empty")
        judgment["criteria"]["golden_patch_has_code_change"] = False

    judgment["passes"] = all(judgment["criteria"].values())
    for reason in deterministic_reasons:
        if reason not in judgment["reject_reasons"]:
            judgment["reject_reasons"].append(reason)

    token_usage = {
        "input_tokens": bot.input_token_count,
        "output_tokens": bot.output_token_count,
    }
    return {
        "task_index": index,
        "instance_id": instance_id,
        "repo": task.get("repo"),
        "base_commit": task.get("base_commit"),
        **judgment,
        "patch_stats": {
            "golden_patch": golden_stats,
            "test_patch": test_stats,
        },
        "token_usage": token_usage,
        "estimated_cost": estimate_cost(token_usage["input_tokens"], token_usage["output_tokens"]),
        "raw_response": response,
    }


def main() -> int:
    args = parse_args()
    tasks_file = ROOT / args.tasks_file
    output_file = ROOT / args.output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)

    existing_ids = load_existing_instance_ids(output_file) if args.skip_existing else set()
    mode = "a" if args.append or args.skip_existing else "w"

    total = 0
    passed = 0
    failed = 0
    cost = 0.0
    with output_file.open(mode, encoding="utf-8") as out:
        for index, task in iter_tasks(tasks_file, args):
            instance_id = task.get("instance_id", f"index-{index}")
            if instance_id in existing_ids:
                continue
            result = judge_task(index, task, args)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            total += 1
            passed += int(bool(result["passes"]))
            failed += int(not result["passes"])
            cost += float(result["estimated_cost"])
            print(
                json.dumps(
                    {
                        "instance_id": result["instance_id"],
                        "passes": result["passes"],
                        "reject_reasons": result["reject_reasons"],
                        "estimated_cost": result["estimated_cost"],
                    },
                    ensure_ascii=False,
                )
            )

    print(
        json.dumps(
            {
                "output_file": str(output_file.relative_to(ROOT)),
                "judged": total,
                "passed": passed,
                "failed": failed,
                "estimated_cost": cost,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
