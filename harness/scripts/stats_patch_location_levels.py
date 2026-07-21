#!/usr/bin/env python3
"""Compute file/function/line location accuracy for generated patches.

Definitions:
- File-level is correct when every gold-patch file is also modified by the
  generated patch. Extra generated files are allowed.
- Function-level is correct when every gold hunk symbol is also touched by the
  generated patch. Symbols are inferred from unified-diff hunk headers.
- Line-level is correct when every gold original-file touched line position is
  also touched by the generated patch. Pure insertions use the insertion anchor.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PATCH_FIELDS = ("patch", "model_patch", "prediction", "patch_diff")
SOURCE_EXTS = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".py",
    ".java",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".cs",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
)
TEST_SEGMENTS = {"test", "tests", "unittest", "unittests", "__tests__"}
HUNK_RE = re.compile(r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? \+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@(?P<section>.*)$")
DIFF_GIT_RE = re.compile(r"^diff --git a/(.*?) b/(.*?)$")


@dataclass
class PatchLocations:
    files: set[str] = field(default_factory=set)
    functions: set[tuple[str, str]] = field(default_factory=set)
    lines_by_file: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))

    @property
    def line_locs(self) -> set[tuple[str, int]]:
        return {(path, line) for path, lines in self.lines_by_file.items() for line in lines}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def is_test_path(path: str) -> bool:
    parts = [p.lower() for p in path.split("/") if p]
    return any(p in TEST_SEGMENTS or p.startswith("test_") or p.endswith("_test") for p in parts)


def keep_path(path: str, *, source_only: bool, exclude_tests: bool) -> bool:
    if not path or path == "/dev/null":
        return False
    if exclude_tests and is_test_path(path):
        return False
    if source_only and not path.lower().endswith(SOURCE_EXTS):
        return False
    return True


def patch_text_from_row(row: dict[str, Any], patch_field: str) -> str:
    if patch_field != "auto":
        return str(row.get(patch_field) or "")
    for key in PATCH_FIELDS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def prediction_label(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl"):
        name = name[:-6]
    return name


def normalize_symbol(section: str) -> str | None:
    section = section.strip()
    if not section:
        return None
    section = re.sub(r"\s+", " ", section)
    section = section.rstrip(" {")

    py_match = re.search(r"\b(class|def)\s+([A-Za-z_]\w*)", section)
    if py_match:
        return f"{py_match.group(1)}:{py_match.group(2)}"

    class_match = re.search(r"\b(class|struct)\s+([A-Za-z_]\w*)", section)
    if class_match:
        return f"{class_match.group(1)}:{class_match.group(2)}"

    # C/C++/Java-ish function or method signature. Capture the token before '('.
    call_match = re.search(r"([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*)\s*\([^;]*\)\s*(?:const)?\s*$", section)
    if call_match:
        return call_match.group(1).replace("::", ".")

    # Fallback for common bare symbols in hunk headers.
    words = re.findall(r"[A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*", section)
    if words:
        return words[-1].replace("::", ".")
    return None


def parse_patch_locations(patch: str, *, source_only: bool, exclude_tests: bool) -> PatchLocations:
    locs = PatchLocations()
    current_file: str | None = None
    old_line: int | None = None
    hunk_added_anchor: int | None = None
    hunk_touched_old = False

    def finish_hunk() -> None:
        nonlocal hunk_added_anchor, hunk_touched_old
        if current_file and hunk_added_anchor is not None and not hunk_touched_old:
            locs.lines_by_file[current_file].add(hunk_added_anchor)
        hunk_added_anchor = None
        hunk_touched_old = False

    for raw in (patch or "").splitlines():
        git_match = DIFF_GIT_RE.match(raw)
        if git_match:
            finish_hunk()
            current_file = normalize_path(git_match.group(2))
            if not keep_path(current_file, source_only=source_only, exclude_tests=exclude_tests):
                current_file = None
            elif current_file != "/dev/null":
                locs.files.add(current_file)
            old_line = None
            continue

        if raw.startswith("+++ "):
            path = normalize_path(raw[4:].strip())
            if path.startswith("b/"):
                path = path[2:]
            if keep_path(path, source_only=source_only, exclude_tests=exclude_tests):
                current_file = path
                locs.files.add(path)
            continue

        hunk_match = HUNK_RE.match(raw)
        if hunk_match:
            finish_hunk()
            old_line = int(hunk_match.group("old"))
            if current_file:
                symbol = normalize_symbol(hunk_match.group("section"))
                if symbol:
                    locs.functions.add((current_file, symbol))
            continue

        if current_file is None or old_line is None:
            continue
        if raw.startswith("\\"):
            continue
        if raw.startswith("-") and not raw.startswith("---"):
            locs.lines_by_file[current_file].add(old_line)
            hunk_touched_old = True
            old_line += 1
        elif raw.startswith("+") and not raw.startswith("+++"):
            if hunk_added_anchor is None:
                hunk_added_anchor = old_line
        else:
            old_line += 1

    finish_hunk()
    return locs


def is_subset(gold: set[Any], pred: set[Any]) -> bool:
    return bool(gold) and gold.issubset(pred)


def evaluate_instance(gold: PatchLocations, pred: PatchLocations) -> dict[str, Any]:
    gold_lines = gold.line_locs
    pred_lines = pred.line_locs
    return {
        "file_scorable": bool(gold.files),
        "file_correct": is_subset(gold.files, pred.files),
        "function_scorable": bool(gold.functions),
        "function_correct": is_subset(gold.functions, pred.functions),
        "line_scorable": bool(gold_lines),
        "line_correct": is_subset(gold_lines, pred_lines),
        "gold_file_count": len(gold.files),
        "pred_file_count": len(pred.files),
        "gold_function_count": len(gold.functions),
        "pred_function_count": len(pred.functions),
        "gold_line_count": len(gold_lines),
        "pred_line_count": len(pred_lines),
        "missing_files": sorted(gold.files - pred.files),
        "missing_functions": sorted(f"{path}:{symbol}" for path, symbol in gold.functions - pred.functions),
        "missing_lines": sorted(f"{path}:{line}" for path, line in gold_lines - pred_lines),
    }


def pct(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 6)


def summarize(rows: list[dict[str, Any]], *, denominator_all: int) -> dict[str, Any]:
    file_den = sum(1 for r in rows if r["file_scorable"])
    function_den = sum(1 for r in rows if r["function_scorable"])
    line_den = sum(1 for r in rows if r["line_scorable"])
    file_correct = sum(1 for r in rows if r["file_correct"])
    function_correct = sum(1 for r in rows if r["function_correct"])
    line_correct = sum(1 for r in rows if r["line_correct"])
    return {
        "instances": len(rows),
        "denominator_all": denominator_all,
        "with_prediction": sum(1 for r in rows if r["has_prediction_patch"]),
        "file": {
            "denominator": file_den,
            "correct": file_correct,
            "accuracy": pct(file_correct, file_den),
            "accuracy_all_instances": pct(file_correct, denominator_all),
        },
        "function": {
            "denominator": function_den,
            "correct": function_correct,
            "accuracy": pct(function_correct, function_den),
            "accuracy_all_instances": pct(function_correct, denominator_all),
        },
        "line": {
            "denominator": line_den,
            "correct": line_correct,
            "accuracy": pct(line_correct, line_den),
            "accuracy_all_instances": pct(line_correct, denominator_all),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--predictions", nargs="+", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "patch_location_metrics")
    ap.add_argument("--patch-field", default="auto", help="Patch field name, or 'auto'.")
    ap.add_argument("--source-only", action="store_true", help="Only count common source-code file extensions.")
    ap.add_argument("--exclude-tests", action="store_true", help="Ignore files under test-like paths.")
    args = ap.parse_args()

    dataset_rows = read_jsonl(args.dataset)
    dataset_ids = [str(row["instance_id"]) for row in dataset_rows]
    dataset_id_set = set(dataset_ids)
    gold_by_id = {
        str(row["instance_id"]): parse_patch_locations(
            str(row.get("golden_patch") or ""),
            source_only=args.source_only,
            exclude_tests=args.exclude_tests,
        )
        for row in dataset_rows
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for pred_path in args.predictions:
        pred_rows = read_jsonl(pred_path)
        pred_patch_by_id: dict[str, str] = {}
        for row in pred_rows:
            iid = str(row.get("instance_id") or "")
            if iid in dataset_id_set:
                pred_patch_by_id[iid] = patch_text_from_row(row, args.patch_field)

        label = prediction_label(pred_path)
        instance_rows: list[dict[str, Any]] = []
        for iid in dataset_ids:
            pred_patch = pred_patch_by_id.get(iid, "")
            pred_locs = parse_patch_locations(
                pred_patch,
                source_only=args.source_only,
                exclude_tests=args.exclude_tests,
            )
            rec = evaluate_instance(gold_by_id[iid], pred_locs)
            rec.update(
                {
                    "prediction": label,
                    "instance_id": iid,
                    "has_prediction_patch": bool(pred_patch.strip()),
                }
            )
            instance_rows.append(rec)

        summary = summarize(instance_rows, denominator_all=len(dataset_ids))
        summary.update(
            {
                "prediction": label,
                "prediction_path": str(pred_path),
                "source_only": args.source_only,
                "exclude_tests": args.exclude_tests,
            }
        )
        summaries.append(summary)

        detail_path = args.out_dir / f"{label}.location_instances.jsonl"
        with detail_path.open("w", encoding="utf-8") as f:
            for row in instance_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_json = args.out_dir / "location_metrics_summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_csv = args.out_dir / "location_metrics_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "prediction",
                "instances",
                "with_prediction",
                "file_correct",
                "file_denominator",
                "file_accuracy",
                "function_correct",
                "function_denominator",
                "function_accuracy",
                "line_correct",
                "line_denominator",
                "line_accuracy",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s["prediction"],
                    s["instances"],
                    s["with_prediction"],
                    s["file"]["correct"],
                    s["file"]["denominator"],
                    s["file"]["accuracy"],
                    s["function"]["correct"],
                    s["function"]["denominator"],
                    s["function"]["accuracy"],
                    s["line"]["correct"],
                    s["line"]["denominator"],
                    s["line"]["accuracy"],
                ]
            )

    print(f"Wrote {summary_json}")
    print(f"Wrote {summary_csv}")
    for s in summaries:
        print(
            f"{s['prediction']}: "
            f"file={s['file']['correct']}/{s['file']['denominator']} ({(s['file']['accuracy'] or 0) * 100:.2f}%) "
            f"function={s['function']['correct']}/{s['function']['denominator']} ({(s['function']['accuracy'] or 0) * 100:.2f}%) "
            f"line={s['line']['correct']}/{s['line']['denominator']} ({(s['line']['accuracy'] or 0) * 100:.2f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
