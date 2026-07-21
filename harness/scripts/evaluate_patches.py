#!/usr/bin/env python3
"""SWE-bench-style evaluator for normal and augmented BRATA tests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux"):
    import resource

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model_patch_filter import filter_model_generated_patch
from scripts.original_suite_mutation_scan import (
    _docker_image,
    _failure_phase,
    _project_name,
    _read_jsonl,
    _run_patch_suite,
    _safe_name,
)

_GOLD_CACHE_LOCKS: dict[str, threading.Lock] = {}
_GOLD_CACHE_LOCKS_GUARD = threading.Lock()


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = list(raw.values())
        if not isinstance(raw, list):
            raise ValueError(f"JSON predictions must be a list or dict: {path}")
        return [r for r in raw if isinstance(r, dict)]
    return _read_jsonl_file(path)


def _load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config must be a JSON object: {p}")
    return data


def _cfg_get(args: argparse.Namespace, config: dict[str, Any], attr: str, default: Any = None) -> Any:
    value = getattr(args, attr, None)
    if value not in (None, "", [], 0, False):
        return value
    return config.get(attr, default)


def _apply_config(args: argparse.Namespace, config: dict[str, Any]) -> argparse.Namespace:
    defaults = {
        "input": "build_success.jsonl",
        "candidate_sources": "gpt5,qwen3",
        "gold_cache_dir": "outputs/eval_gold_cache",
        "eval_cmd": "",
        "normal_eval_cmd": "",
        "aug_eval_cmd": "",
        "repo_dir_template": "/home/{project_name}",
        "image_namespace": "dongqa930",
        "timeout": 7200,
        "jobs": 1,
        "docker_network": os.environ.get("BRATA_DOCKER_NETWORK", ""),
        "open_file_limit": 4096,
    }
    for key, default in defaults.items():
        setattr(args, key, _cfg_get(args, config, key, default))
    for key in ("predictions", "suite_manifest", "instances"):
        setattr(args, key, _cfg_get(args, config, key, None))
    for key in ("offset", "limit"):
        setattr(args, key, int(_cfg_get(args, config, key, 0) or 0))
    for key in ("aug_compare_output", "no_gold_cache", "no_test_patch", "no_sanitize_build_run", "force_rerun", "use_fix_run"):
        setattr(args, key, bool(_cfg_get(args, config, key, False)))
    if not args.mode:
        args.mode = config.get("mode")
    if not args.out_dir:
        args.out_dir = config.get("out_dir")
    return args


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _index_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r.get("instance_id") or ""): r for r in rows if r.get("instance_id")}


def _select_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.instances:
        wanted = set(args.instances)
        rows = [r for r in rows if str(r.get("instance_id") or "") in wanted]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def _candidate_patches(row: dict[str, Any], args: argparse.Namespace) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    sources = {s.strip() for s in args.candidate_sources.split(",") if s.strip()}
    if "gpt5" in sources:
        patch = filter_model_generated_patch(str(row.get("gpt5_patch") or ""))
        if patch.strip():
            out.append({"candidate_id": "gpt5", "source": "gpt5", "patch": patch})
    if "qwen3" in sources:
        patch = filter_model_generated_patch(str(row.get("qwen3_patch") or ""))
        if patch.strip():
            out.append({"candidate_id": "qwen3", "source": "qwen3", "patch": patch})
    return out


def _load_predictions(path: Path | None) -> dict[str, list[dict[str, str]]]:
    if path is None:
        return {}
    by_instance: dict[str, list[dict[str, str]]] = {}
    for row in _read_json_or_jsonl(path):
        iid = str(row.get("instance_id") or "").strip()
        patch = filter_model_generated_patch(
            str(
                row.get("patch")
                or row.get("model_patch")
                or row.get("prediction")
                or row.get("patch_diff")
                or ""
            )
        ).strip()
        if not iid or not patch:
            continue
        cid = str(
            row.get("candidate_id")
            or row.get("model_name_or_path")
            or row.get("model_name")
            or row.get("id")
            or f"pred_{len(by_instance.get(iid, [])) + 1}"
        )
        by_instance.setdefault(iid, []).append({"candidate_id": cid, "source": "prediction", "patch": patch})
    return by_instance


def _all_candidates(row: dict[str, Any], args: argparse.Namespace, predictions: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    cands = _candidate_patches(row, args)
    cands.extend(predictions.get(str(row.get("instance_id") or ""), []))
    return cands


def _eval_cmd_for(mode: str, suite: dict[str, Any] | None, args: argparse.Namespace) -> str:
    if mode == "normal":
        return args.normal_eval_cmd or args.eval_cmd or ""
    assert suite is not None
    return str(suite.get("eval_cmd") or args.aug_eval_cmd or args.eval_cmd or "")


def _status_from_run(result: dict[str, Any]) -> str:
    rc = int(result.get("exit_code", 1))
    phase = str(result.get("failure_phase") or _failure_phase(rc, result.get("stdout_tail", ""), result.get("stderr_tail", "")))
    if rc == 0:
        return "pass"
    if phase == "apply":
        return "apply_error"
    if phase == "build_or_compile":
        return "build_error"
    if phase == "timeout":
        return "timeout"
    if phase in {"infra", "suite_config"}:
        return "infra_error"
    return "test_failed"


def _normal_verdict(status: str) -> str:
    return "pass" if status == "pass" else "fail"


def _aug_verdict(gold: dict[str, Any], candidate: dict[str, Any], *, compare_output: bool) -> str:
    gold_status = _status_from_run(gold)
    cand_status = _status_from_run(candidate)
    if gold_status != "pass":
        return "invalid_aug_test"
    if cand_status != "pass":
        return "killed"
    if compare_output:
        if _sha(gold.get("stdout_tail", "")) != _sha(candidate.get("stdout_tail", "")):
            return "behavior_mismatch"
    return "match"


def _suite_cache_key(row: dict[str, Any], suite: dict[str, Any], image: str, eval_cmd: str, test_patch: str) -> str:
    payload = {
        "instance_id": row.get("instance_id"),
        "image": image,
        "base_commit": row.get("issue_base_commit") or row.get("base_commit") or "",
        "gold_patch_sha256": _sha(str(row.get("golden_patch") or "")),
        "test_patch_sha256": _sha(test_patch),
        "eval_cmd_sha256": _sha(eval_cmd),
        "suite_id": suite.get("suite_id"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _read_test_patch(suite: dict[str, Any]) -> str:
    path = Path(str(suite.get("test_patch_path") or ""))
    if not path.is_absolute():
        path = ROOT / path
    return path.read_text(encoding="utf-8")


def _normal_report_path(out_dir: Path, instance_id: str, candidate_id: str) -> Path:
    return out_dir / "normal" / "instances" / _safe_name(instance_id) / _safe_name(candidate_id) / "report.json"


def _aug_report_path(out_dir: Path, instance_id: str, candidate_id: str, suite_id: str) -> Path:
    return (
        out_dir
        / "augmented"
        / "instances"
        / _safe_name(instance_id)
        / _safe_name(candidate_id)
        / _safe_name(suite_id or "suite")
        / "report.json"
    )


def _load_completed(path: Path, *, force: bool) -> dict[str, Any] | None:
    if force or not path.exists():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["completed_cache_hit"] = True
        return rec
    except Exception:
        return None


def _write_report(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_candidate_normal(
    row: dict[str, Any],
    cand: dict[str, str],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    iid = str(row.get("instance_id") or "")
    image = _docker_image(row, args.image_namespace)
    project = _project_name(row)
    container_repo = args.repo_dir_template.format(project_name=project)
    base = str(row.get("issue_base_commit") or row.get("base_commit") or "")
    suite_patch = "" if args.no_test_patch else str(row.get("test_patch") or "")
    eval_cmd = _eval_cmd_for("normal", None, args)
    report_path = _normal_report_path(out_dir, iid, cand["candidate_id"])
    cached = _load_completed(report_path, force=args.force_rerun)
    if cached is not None:
        return cached
    cdir = report_path.parent
    result = _run_patch_suite(
        image=image,
        container_repo=container_repo,
        base_commit=base,
        suite_patch=suite_patch,
        candidate_patch=cand["patch"],
        suite_cmd=eval_cmd,
        sanitize_build_run=not args.no_sanitize_build_run,
        out_dir=cdir,
        timeout=args.timeout,
        docker_network=args.docker_network,
        use_fix_run=args.use_fix_run,
    )
    status = _status_from_run(result)
    rec = {
        "mode": "normal",
        "instance_id": iid,
        "candidate_id": cand["candidate_id"],
        "candidate_source": cand["source"],
        "eval_cmd": eval_cmd or "build_run.sh",
        "status": status,
        "verdict": _normal_verdict(status),
        "failure_phase": result.get("failure_phase", ""),
        "exit_code": result.get("exit_code"),
        "runtime_sec": result.get("runtime_sec"),
        "output_dir": _rel(cdir),
        "stdout_tail": result.get("stdout_tail", ""),
        "stderr_tail": result.get("stderr_tail", ""),
    }
    _write_report(report_path, rec)
    return rec


def _run_gold_cached(
    row: dict[str, Any],
    suite: dict[str, Any],
    *,
    image: str,
    container_repo: str,
    base: str,
    test_patch: str,
    eval_cmd: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, Any], bool]:
    cache_key = _suite_cache_key(row, suite, image, eval_cmd, test_patch)
    with _GOLD_CACHE_LOCKS_GUARD:
        lock = _GOLD_CACHE_LOCKS.setdefault(cache_key, threading.Lock())
    with lock:
        return _run_gold_cached_locked(
            row,
            suite,
            image=image,
            container_repo=container_repo,
            base=base,
            test_patch=test_patch,
            eval_cmd=eval_cmd,
            args=args,
            out_dir=out_dir,
            cache_key=cache_key,
        )


def _run_gold_cached_locked(
    row: dict[str, Any],
    suite: dict[str, Any],
    *,
    image: str,
    container_repo: str,
    base: str,
    test_patch: str,
    eval_cmd: str,
    args: argparse.Namespace,
    out_dir: Path,
    cache_key: str,
) -> tuple[dict[str, Any], bool]:
    cache_dir = args.gold_cache_dir / _safe_name(str(row.get("instance_id") or "")) / _safe_name(str(suite.get("suite_id") or "")) / cache_key
    cache_result = cache_dir / "gold_result.json"
    if cache_result.exists() and not args.no_gold_cache:
        return json.loads(cache_result.read_text(encoding="utf-8")), True
    run_dir = out_dir / "augmented" / "gold_cache_runs" / _safe_name(str(row.get("instance_id") or "")) / _safe_name(str(suite.get("suite_id") or ""))
    result = _run_patch_suite(
        image=image,
        container_repo=container_repo,
        base_commit=base,
        suite_patch=test_patch,
        candidate_patch=str(row.get("golden_patch") or ""),
        suite_cmd=eval_cmd,
        sanitize_build_run=not args.no_sanitize_build_run,
        out_dir=run_dir,
        timeout=args.timeout,
        docker_network=args.docker_network,
        use_fix_run=args.use_fix_run,
    )
    record = {
        "cache_key": cache_key,
        "instance_id": row.get("instance_id"),
        "suite_id": suite.get("suite_id"),
        "status": _status_from_run(result),
        **result,
        "output_dir": _rel(run_dir),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_result.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record, False


def _run_candidate_augmented(
    row: dict[str, Any],
    cand: dict[str, str],
    suite: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    iid = str(row.get("instance_id") or "")
    image = _docker_image(row, args.image_namespace)
    project = _project_name(row)
    container_repo = args.repo_dir_template.format(project_name=project)
    base = str(row.get("issue_base_commit") or row.get("base_commit") or "")
    test_patch = _read_test_patch(suite)
    eval_cmd = _eval_cmd_for("augmented", suite, args)
    gold, cache_hit = _run_gold_cached(
        row,
        suite,
        image=image,
        container_repo=container_repo,
        base=base,
        test_patch=test_patch,
        eval_cmd=eval_cmd,
        args=args,
        out_dir=out_dir,
    )
    cdir = (
        out_dir
        / "augmented"
        / "instances"
        / _safe_name(iid)
        / _safe_name(cand["candidate_id"])
        / _safe_name(str(suite.get("suite_id") or "suite"))
    )
    report_path = cdir / "report.json"
    cached = _load_completed(report_path, force=args.force_rerun)
    if cached is not None:
        return cached
    candidate = _run_patch_suite(
        image=image,
        container_repo=container_repo,
        base_commit=base,
        suite_patch=test_patch,
        candidate_patch=cand["patch"],
        suite_cmd=eval_cmd,
        sanitize_build_run=not args.no_sanitize_build_run,
        out_dir=cdir,
        timeout=args.timeout,
        docker_network=args.docker_network,
        use_fix_run=args.use_fix_run,
    )
    cand_status = _status_from_run(candidate)
    verdict = _aug_verdict(gold, candidate, compare_output=args.aug_compare_output)
    rec = {
        "mode": "augmented",
        "instance_id": iid,
        "candidate_id": cand["candidate_id"],
        "candidate_source": cand["source"],
        "suite_id": suite.get("suite_id", ""),
        "strategy": suite.get("strategy", ""),
        "source_survivor": suite.get("source_survivor", ""),
        "behavior_gap_id": suite.get("behavior_gap_id", ""),
        "eval_cmd": eval_cmd or "build_run.sh",
        "gold_cache_hit": cache_hit,
        "gold_status": gold.get("status") or _status_from_run(gold),
        "candidate_status": cand_status,
        "verdict": verdict,
        "candidate_failure_phase": candidate.get("failure_phase", ""),
        "candidate_exit_code": candidate.get("exit_code"),
        "candidate_runtime_sec": candidate.get("runtime_sec"),
        "gold_cache_key": gold.get("cache_key", ""),
        "output_dir": _rel(cdir),
        "stdout_tail": candidate.get("stdout_tail", ""),
        "stderr_tail": candidate.get("stderr_tail", ""),
    }
    _write_report(report_path, rec)
    return rec


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "by_mode": {},
        "by_verdict": {},
        "unique_instances": len({r.get("instance_id") for r in rows}),
    }
    for row in rows:
        mode = str(row.get("mode") or "")
        verdict = str(row.get("verdict") or "")
        summary["by_mode"][mode] = summary["by_mode"].get(mode, 0) + 1
        summary["by_verdict"][verdict] = summary["by_verdict"].get(verdict, 0) + 1
    detected = [r for r in rows if r.get("mode") == "augmented" and r.get("verdict") in {"killed", "behavior_mismatch"}]
    summary["augmented_detected_instances"] = len({r.get("instance_id") for r in detected})
    summary["augmented_detected_candidates"] = len({(r.get("instance_id"), r.get("candidate_id")) for r in detected})
    normal_failed = [r for r in rows if r.get("mode") == "normal" and r.get("verdict") == "fail"]
    normal_passed = [r for r in rows if r.get("mode") == "normal" and r.get("verdict") == "pass"]
    summary["normal_failed_instances"] = len({r.get("instance_id") for r in normal_failed})
    summary["normal_passed_instances"] = len({r.get("instance_id") for r in normal_passed})
    summary["completed_cache_hits"] = sum(1 for r in rows if r.get("completed_cache_hit"))
    return summary


def _make_run_report(
    *,
    rows: list[dict[str, Any]],
    selected_instances: list[dict[str, Any]],
    candidate_counts: dict[str, int],
    out_dir: Path,
    mode: str,
) -> dict[str, Any]:
    dataset_ids = {str(r.get("instance_id") or "") for r in selected_instances if r.get("instance_id")}
    completed_ids = {str(r.get("instance_id") or "") for r in rows if r.get("instance_id")}
    error_ids = {
        str(r.get("instance_id") or "")
        for r in rows
        if str(r.get("verdict") or "") in {"invalid_aug_test"}
        or str(r.get("status") or "") in {"infra_error", "timeout"}
        or str(r.get("candidate_status") or "") in {"infra_error", "timeout"}
    }
    submitted_ids = {iid for iid, n in candidate_counts.items() if n > 0}
    empty_patch_ids = {iid for iid in dataset_ids if candidate_counts.get(iid, 0) == 0}
    detected = {
        str(r.get("instance_id") or "")
        for r in rows
        if r.get("verdict") in {"fail", "killed", "behavior_mismatch"}
    }
    unresolved = completed_ids - detected - error_ids
    report = {
        "schema_version": 1,
        "mode": mode,
        "total_instances": len(dataset_ids),
        "submitted_instances": len(submitted_ids),
        "completed_instances": len(completed_ids),
        "detected_instances": len(detected),
        "undetected_instances": len(unresolved),
        "empty_patch_instances": len(empty_patch_ids),
        "error_instances": len(error_ids),
        "submitted_ids": sorted(submitted_ids),
        "completed_ids": sorted(completed_ids),
        "detected_ids": sorted(detected),
        "undetected_ids": sorted(unresolved),
        "empty_patch_ids": sorted(empty_patch_ids),
        "error_ids": sorted(error_ids),
    }
    report_path = out_dir / mode / "run_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _run_task(
    row: dict[str, Any],
    cand: dict[str, str],
    suite: dict[str, Any] | None,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    try:
        if args.mode == "normal":
            return _run_candidate_normal(row, cand, args, out_dir)
        assert suite is not None
        return _run_candidate_augmented(row, cand, suite, args, out_dir)
    except Exception as exc:
        iid = str(row.get("instance_id") or "")
        suite_id = str((suite or {}).get("suite_id") or "")
        rec = {
            "mode": args.mode,
            "instance_id": iid,
            "candidate_id": cand.get("candidate_id", ""),
            "candidate_source": cand.get("source", ""),
            "suite_id": suite_id,
            "verdict": "error",
            "status": "infra_error",
            "error": str(exc),
            "traceback": traceback.format_exc()[-4000:],
        }
        report_path = (
            _normal_report_path(out_dir, iid, cand.get("candidate_id", "unknown"))
            if args.mode == "normal"
            else _aug_report_path(out_dir, iid, cand.get("candidate_id", "unknown"), suite_id)
        )
        _write_report(report_path, rec)
        return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="JSON config file. CLI args override config values.")
    ap.add_argument("--mode", choices=["normal", "augmented"])
    ap.add_argument("--input")
    ap.add_argument("--out-dir")
    ap.add_argument("--instances", nargs="*")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--candidate-sources")
    ap.add_argument("--predictions")
    ap.add_argument("--suite-manifest", help="Required for augmented mode.")
    ap.add_argument("--gold-cache-dir")
    ap.add_argument("--eval-cmd", help="Fallback eval command. Empty means build_run.sh.")
    ap.add_argument("--normal-eval-cmd", help="Normal-mode eval command override.")
    ap.add_argument("--aug-eval-cmd", help="Augmented-mode eval command override.")
    ap.add_argument("--aug-compare-output", action="store_true", help="Also compare stdout tails when candidate exits 0.")
    ap.add_argument("--no-gold-cache", action="store_true")
    ap.add_argument("--no-test-patch", action="store_true", help="Normal mode: do not apply original test_patch.")
    ap.add_argument("--no-sanitize-build-run", action="store_true")
    ap.add_argument("--repo-dir-template")
    ap.add_argument("--image-namespace")
    ap.add_argument("--timeout", type=int)
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--docker-network")
    ap.add_argument("--force-rerun", action="store_true", help="Do not reuse existing per-task report.json files.")
    ap.add_argument("--open-file-limit", type=int)
    ap.add_argument(
        "--use-fix-run",
        action="store_true",
        help="Copy suite.patch to /home/test.patch and candidate.patch to /home/fix.patch, then run fix_run.sh instead of applying patches directly.",
    )
    args = ap.parse_args()
    args = _apply_config(args, _load_config(args.config))
    if not args.mode:
        ap.error("--mode is required unless provided in --config")
    if not args.out_dir:
        ap.error("--out-dir is required unless provided in --config")

    if sys.platform.startswith("linux") and args.open_file_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (args.open_file_limit, args.open_file_limit))

    rows = _select_rows(_read_jsonl(Path(args.input)), args)
    row_by_id = _index_rows(rows)
    predictions = _load_predictions(Path(args.predictions) if args.predictions else None)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.gold_cache_dir = Path(args.gold_cache_dir)
    if not args.gold_cache_dir.is_absolute():
        args.gold_cache_dir = ROOT / args.gold_cache_dir
    if args.docker_network:
        os.environ["BRATA_DOCKER_NETWORK"] = args.docker_network

    tasks: list[tuple[dict[str, Any], dict[str, str], dict[str, Any] | None]] = []
    candidate_counts: dict[str, int] = {}
    if args.mode == "normal":
        for row in rows:
            cands = _all_candidates(row, args, predictions)
            candidate_counts[str(row.get("instance_id") or "")] = len(cands)
            for cand in cands:
                tasks.append((row, cand, None))
    else:
        if not args.suite_manifest:
            ap.error("--suite-manifest is required for --mode augmented")
        suites_by_instance: dict[str, list[dict[str, Any]]] = {}
        for suite in _read_jsonl_file(Path(args.suite_manifest)):
            iid = str(suite.get("instance_id") or "")
            if iid in row_by_id:
                suites_by_instance.setdefault(iid, []).append(suite)
        for iid, row in row_by_id.items():
            cands = _all_candidates(row, args, predictions)
            candidate_counts[iid] = len(cands)
            for cand in cands:
                for suite in suites_by_instance.get(iid, []):
                    tasks.append((row, cand, suite))

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = []
        for row, cand, suite in tasks:
            futs.append(ex.submit(_run_task, row, cand, suite, args, out_dir))
        for i, fut in enumerate(as_completed(futs), start=1):
            rec = fut.result()
            results.append(rec)
            print(
                f"[{i}/{len(futs)}] {rec.get('mode')} {rec.get('instance_id')} "
                f"{rec.get('candidate_id')} {rec.get('suite_id', '')} -> {rec.get('verdict')}",
                flush=True,
            )

    results.sort(key=lambda r: (str(r.get("instance_id")), str(r.get("candidate_id")), str(r.get("suite_id", ""))))
    _write_jsonl(out_dir / args.mode / "results.jsonl", results)
    summary = _summarize(results)
    summary["run_report"] = _make_run_report(
        rows=results,
        selected_instances=rows,
        candidate_counts=candidate_counts,
        out_dir=out_dir,
        mode=args.mode,
    )
    (out_dir / args.mode / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
