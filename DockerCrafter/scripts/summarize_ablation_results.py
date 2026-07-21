import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pipeline_result(record: dict[str, Any], experiment_name: str) -> dict[str, Any] | None:
    output_path = record.get("output_path")
    if output_path:
        path = ROOT / output_path
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

    instance_id = record.get("instance_id")
    if not instance_id:
        return None
    fallback = ROOT / "pipeline_results" / "ablation" / experiment_name / f"{str(instance_id).replace('/', '_')}.json"
    if fallback.exists():
        return json.loads(fallback.read_text(encoding="utf-8"))
    return None


def phase_by_name(result: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return [phase for phase in result.get("phases", []) if phase.get("name") == name]


def classify(result: dict[str, Any]) -> dict[str, bool]:
    build_base_phases = phase_by_name(result, "build_base_image")
    verify_phases = phase_by_name(result, "verify_reproduction")
    debugger_phases = phase_by_name(result, "verification_debugger")

    base_image_success = any(phase.get("success") is True for phase in build_base_phases)
    direct_verify_success = any(phase.get("success") is True for phase in verify_phases)
    debugger_recovered = any(phase.get("success") is True for phase in debugger_phases)
    final_success = result.get("success") is True and result.get("final_status") == "success"

    return {
        "base_image_success": base_image_success,
        "direct_verify_success": direct_verify_success,
        "debugger_recovered": debugger_recovered,
        "final_success": final_success,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize CXXCrafter ablation batch results.")
    parser.add_argument("--summary-file", required=True)
    parser.add_argument(
        "--experiment",
        choices=["no-cog", "no-debug"],
        required=True,
        help="Use no-cog to report direct and debugger-recovered counts; use no-debug for direct-only count.",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_file)
    records = load_jsonl(summary_path)
    counts: Counter[str] = Counter()
    missing_results: list[str] = []
    failure_categories: Counter[str] = Counter()

    for record in records:
        result = load_pipeline_result(record, args.experiment.replace("-", "_"))
        if result is None:
            missing_results.append(str(record.get("instance_id") or record.get("index")))
            continue

        labels = classify(result)
        counts["tasks_with_results"] += 1
        for name, enabled in labels.items():
            if enabled:
                counts[name] += 1
        if result.get("failure_category"):
            failure_categories[str(result["failure_category"])] += 1

    payload: dict[str, Any] = {
        "experiment": args.experiment,
        "summary_file": str(summary_path),
        "total_records": len(records),
        "tasks_with_results": counts["tasks_with_results"],
        "missing_result_count": len(missing_results),
        "base_image_success": counts["base_image_success"],
        "direct_verify_success": counts["direct_verify_success"],
        "debugger_recovered": counts["debugger_recovered"],
        "final_success": counts["final_success"],
        "failure_categories": dict(failure_categories),
    }

    if args.experiment == "no-cog":
        payload["no_cog_no_debug"] = counts["direct_verify_success"]
        payload["no_cog"] = counts["direct_verify_success"] + counts["debugger_recovered"]
    else:
        payload["no_debug"] = counts["direct_verify_success"]

    if missing_results:
        payload["missing_results"] = missing_results

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
