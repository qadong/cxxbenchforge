#!/usr/bin/env python3
"""Scan original-suite robustness against mutants and plausible patches.

This evaluates the existing dataset/project suite, not generated PBT harnesses.

For each selected row:
  base + suite patch + golden_patch -> expected pass
  base + suite patch + candidate    -> killed if fail, survived if pass
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model_patch_filter import filter_model_generated_patch
from src.pbt_agent.docker_cleanup import run_docker_with_cleanup
from src.pbt_agent.docker_stages import find_rule_based_mutations
from src.utils import apply_mirror_registry, normalize_brata_image_tag


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_text(path: Path, text: str) -> None:
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(text or "", encoding="utf-8")


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:160] or "unknown"


def _tail(text: str, limit: int = 4000) -> str:
    text = text or ""
    return text[-limit:]


def _normalize_proxy_value(value: str) -> str:
    value = (value or "").strip()
    if re.fullmatch(r"\d{2,5}", value):
        return f"http://127.0.0.1:{value}"
    return value


def _docker_proxy_values() -> tuple[str, str, str]:
    docker_http_proxy = os.environ.get("BRATA_DOCKER_HTTP_PROXY", "").strip()
    http_proxy = (
        docker_http_proxy
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    https_proxy = (
        os.environ.get("BRATA_DOCKER_HTTPS_PROXY")
        or docker_http_proxy
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or http_proxy
    ).strip()
    no_proxy = (
        os.environ.get("BRATA_DOCKER_NO_PROXY")
        or os.environ.get("NO_PROXY")
        or os.environ.get("no_proxy")
        or ""
    ).strip()
    return _normalize_proxy_value(http_proxy), _normalize_proxy_value(https_proxy), no_proxy


def _docker_run_base(docker_network: str) -> list[str]:
    cmd = ["docker", "run", "--rm"]
    if docker_network:
        cmd += ["--network", docker_network]
    http_proxy, https_proxy, no_proxy = _docker_proxy_values()
    if http_proxy:
        cmd += ["-e", f"HTTP_PROXY={http_proxy}", "-e", f"http_proxy={http_proxy}"]
    if https_proxy:
        cmd += ["-e", f"HTTPS_PROXY={https_proxy}", "-e", f"https_proxy={https_proxy}"]
    if no_proxy:
        cmd += ["-e", f"NO_PROXY={no_proxy}", "-e", f"no_proxy={no_proxy}"]
    return cmd


def _verdict_from_result(result: dict[str, Any]) -> str:
    rc = int(result["exit_code"])
    if rc == 0:
        return "survived"
    if result.get("failure_phase") in {"apply", "suite_config"}:
        return "invalid"
    if result.get("failure_phase") in {"timeout", "infra"}:
        return "error"
    if result.get("failure_phase") == "build_or_compile":
        return "invalid"
    if rc in {124, 125, 126, 127}:
        return "error"
    return "killed"


def _failure_phase(exit_code: int, stdout: str, stderr: str) -> str:
    blob = f"{stdout}\n{stderr}"
    if exit_code == 0:
        return "pass"
    if "APPLY_FAIL:" in blob:
        return "apply"
    if exit_code == 3 or "NO_SUITE_CMD_OR_BUILD_RUN_SH" in blob:
        return "suite_config"
    if exit_code == 124 or "[timeout]" in blob:
        return "timeout"
    if exit_code in {125, 126, 127}:
        return "infra"
    if re.search(r"\b(Errors while running CTest|The following tests FAILED|Test #\d+:|FAILED|Failure|Assertion|EXPECT_|CHECK\(|ctest|tests? failed|SegFault|Subprocess aborted)\b", blob):
        return "test"
    if re.search(r"\b(error:|undefined reference|No such file|not found|command not found|make(?:\[\d+\])?: \*\*\*)", blob, re.I):
        return "build_or_compile"
    return "nonzero"


def _scan_one_instance(
    *,
    row: dict[str, Any],
    position: int,
    args: argparse.Namespace,
    sources: set[str],
    external: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    iid = str(row.get("instance_id") or "")
    project = _project_name(row)
    container_repo = args.repo_dir_template.format(project_name=project)
    image = _docker_image(row, args.image_namespace)
    base = str(row.get("issue_base_commit") or row.get("base_commit") or "").strip()
    golden_patch = str(row.get("golden_patch") or "")
    suite_patch = "" if args.no_test_patch else str(row.get("test_patch") or "")
    inst_dir = args.out_dir / _safe_name(iid)
    inst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{position}] {iid}", flush=True)
    instance_t0 = time.monotonic()

    record: dict[str, Any] = {
        "instance_id": iid,
        "project_name": project,
        "docker_image": image,
        "container_repo": container_repo,
        "suite_cmd": args.suite_cmd or "build_run.sh",
        "suite_patch": "none" if args.no_test_patch else "test_patch",
        "candidates": [],
    }
    if not image or not base or not golden_patch.strip():
        record["status"] = "skip"
        record["reason"] = "missing image/base/golden_patch"
        record["runtime_sec"] = round(time.monotonic() - instance_t0, 3)
        return record

    golden = _run_patch_suite(
        image=image,
        container_repo=container_repo,
        base_commit=base,
        suite_patch=suite_patch,
        candidate_patch=golden_patch,
        suite_cmd=args.suite_cmd,
        sanitize_build_run=not args.no_sanitize_build_run,
        out_dir=inst_dir / "golden",
        timeout=args.timeout,
        docker_network=args.docker_network,
        use_fix_run=args.use_fix_run,
    )
    record["golden"] = golden
    if golden["exit_code"] != 0:
        record["status"] = "golden_failed"
        record["runtime_sec"] = round(time.monotonic() - instance_t0, 3)
        print(f"  [{position}] golden_failed exit={golden['exit_code']}", flush=True)
        return record

    counts = {"killed": 0, "survived": 0, "invalid": 0, "errors": 0}
    candidates = _candidate_patches(row, sources=sources, max_mutants=args.max_mutants, external=external)
    if not candidates:
        print(f"  [{position}] no_candidates for sources={','.join(sorted(sources))}", flush=True)
    for idx, cand in enumerate(candidates, start=1):
        cid = f"{idx:03d}_{_safe_name(cand['source'])}_{_safe_name(cand['id'])}"
        result = _run_patch_suite(
            image=image,
            container_repo=container_repo,
            base_commit=base,
            suite_patch=suite_patch,
            candidate_patch=cand["patch"],
            suite_cmd=args.suite_cmd,
            sanitize_build_run=not args.no_sanitize_build_run,
            out_dir=inst_dir / cid,
            timeout=args.timeout,
            docker_network=args.docker_network,
            use_fix_run=args.use_fix_run,
        )
        rc = int(result["exit_code"])
        verdict = _verdict_from_result(result)
        if verdict == "error":
            counts["errors"] += 1
        else:
            counts[verdict] += 1
        cand_rec = {
            "source": cand["source"],
            "id": cand["id"],
            "description": cand.get("description", ""),
            "verdict": verdict,
            **result,
        }
        record["candidates"].append(cand_rec)
        print(
            f"  [{position}] {cand['source']}:{cand['id']} -> {verdict} "
            f"exit={rc} runtime_sec={result.get('runtime_sec')}",
            flush=True,
        )

    record["status"] = "done"
    record["runtime_sec"] = round(time.monotonic() - instance_t0, 3)
    record["aggregate"] = {
        "n_candidates": len(record["candidates"]),
        **counts,
    }
    return record


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _parse_instance_id(instance_id: str) -> tuple[str, int] | None:
    m = re.match(r"^[^_]+__(.+)-(\d+)$", instance_id or "")
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _project_name(row: dict[str, Any]) -> str:
    project = str(row.get("project_name") or "").strip()
    if project:
        return project
    parsed = _parse_instance_id(str(row.get("instance_id") or ""))
    return parsed[0] if parsed else "project"


def _docker_image(row: dict[str, Any], namespace: str) -> str:
    tag = str(row.get("image_tag") or "").strip()
    if not tag:
        project = _project_name(row)
        pull = row.get("pull_number")
        if pull is None:
            parsed = _parse_instance_id(str(row.get("instance_id") or ""))
            pull = parsed[1] if parsed else None
        if pull is not None:
            tag = f"{project}:{pull}"
    return apply_mirror_registry(normalize_brata_image_tag(tag, namespace=namespace))


def _load_external_mutations(path: Path | None) -> dict[str, list[dict[str, str]]]:
    if path is None:
        return {}
    by_instance: dict[str, list[dict[str, str]]] = {}
    for row in _read_jsonl(path):
        iid = str(row.get("instance_id") or "").strip()
        patch = str(row.get("patch") or "").strip()
        if not iid or not patch:
            continue
        by_instance.setdefault(iid, []).append({
            "id": str(row.get("mutation_id") or f"external_{len(by_instance.get(iid, [])) + 1}"),
            "patch": patch,
            "rationale": str(row.get("rationale") or ""),
        })
    return by_instance


def _candidate_patches(
    row: dict[str, Any],
    *,
    sources: set[str],
    max_mutants: int,
    external: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    golden = str(row.get("golden_patch") or "")
    if "rules" in sources:
        for idx, (desc, patch) in enumerate(
            find_rule_based_mutations(golden, min_total=max_mutants, per_rule_max=2)[:max_mutants],
            start=1,
        ):
            out.append({
                "source": "rules",
                "id": f"rule_{idx}",
                "description": desc,
                "patch": patch,
            })
    if "gpt5" in sources:
        patch = filter_model_generated_patch(str(row.get("gpt5_patch") or ""))
        if patch.strip():
            out.append({"source": "plausible", "id": "gpt5", "description": "gpt5_patch", "patch": patch})
    if "qwen3" in sources:
        patch = filter_model_generated_patch(str(row.get("qwen3_patch") or ""))
        if patch.strip():
            out.append({"source": "plausible", "id": "qwen3", "description": "qwen3_patch", "patch": patch})
    if "external" in sources:
        for item in external.get(str(row.get("instance_id") or ""), []):
            out.append({
                "source": "external",
                "id": item["id"],
                "description": item.get("rationale", ""),
                "patch": item["patch"],
            })
    return out


def _detect_reset_warning(script_text: str) -> bool:
    return bool(re.search(r"\bgit\s+(checkout|reset)\b", script_text or ""))


def _run_patch_suite(
    *,
    image: str,
    container_repo: str,
    base_commit: str,
    suite_patch: str,
    candidate_patch: str,
    suite_cmd: str,
    sanitize_build_run: bool,
    out_dir: Path,
    timeout: int,
    docker_network: str,
    use_fix_run: bool = False,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_patch_path = out_dir / "suite.patch"
    candidate_patch_path = out_dir / "candidate.patch"
    _write_text(suite_patch_path, suite_patch)
    _write_text(candidate_patch_path, candidate_patch)
    patch_dir = Path(tempfile.mkdtemp(prefix="orig_suite_patches_"))
    try:
        shutil.copy2(suite_patch_path, patch_dir / "suite.patch")
        shutil.copy2(candidate_patch_path, patch_dir / "candidate.patch")
        inner = r"""set -euo pipefail
REPO="$CONTAINER_REPO"
cd "$REPO"
git config --global --add safe.directory "$REPO" 2>/dev/null || true
HTTP_PROXY_EFFECTIVE="${HTTP_PROXY:-${http_proxy:-}}"
HTTPS_PROXY_EFFECTIVE="${HTTPS_PROXY:-${https_proxy:-$HTTP_PROXY_EFFECTIVE}}"
if [ -n "$HTTP_PROXY_EFFECTIVE" ]; then git config --global http.proxy "$HTTP_PROXY_EFFECTIVE"; fi
if [ -n "$HTTPS_PROXY_EFFECTIVE" ]; then git config --global https.proxy "$HTTPS_PROXY_EFFECTIVE"; fi
git clean -fdx
git reset --hard
git checkout -f "$BASE_COMMIT"

apply_if_nonempty() {
  local file="$1"
  local label="$2"
  if [ ! -s "$file" ]; then
    return 0
  fi
  if git apply --ignore-space-change --ignore-whitespace --whitespace=fix "$file" 2>/tmp/orig_suite_git_apply.err; then
    echo "APPLY_OK:$label"
    return 0
  fi
  if patch -p1 --batch --forward < "$file" 2>/tmp/orig_suite_patch.err; then
    echo "APPLY_OK_PATCH_P1:$label" >&2
    return 0
  fi
  echo "APPLY_FAIL:$label" >&2
  cat /tmp/orig_suite_git_apply.err >&2 || true
  cat /tmp/orig_suite_patch.err >&2 || true
  exit 2
}

if [ "$USE_FIX_RUN" = "1" ]; then
  cp /patches/suite.patch /home/test.patch
  cp /patches/candidate.patch /home/fix.patch
  if [ -n "$SUITE_CMD" ]; then
    bash -lc "$SUITE_CMD"
  elif [ -f /home/fix_run.sh ]; then
    if grep -q "cd /home/rapidjson" /home/fix_run.sh; then
      sed -i 's#^\./unittest$#./bin/unittest#' /home/fix_run.sh
    fi
    bash /home/fix_run.sh
  else
    echo "NO_SUITE_CMD_OR_FIX_RUN_SH" >&2
    exit 3
  fi
else
  apply_if_nonempty /patches/suite.patch suite
  apply_if_nonempty /patches/candidate.patch candidate

  if [ -n "$SUITE_CMD" ]; then
    bash -lc "$SUITE_CMD"
  else
    BUILD_SCRIPT=""
    if [ -f "$REPO/build_run.sh" ]; then
      BUILD_SCRIPT="$REPO/build_run.sh"
    elif [ -f /home/build_run.sh ]; then
      BUILD_SCRIPT=/home/build_run.sh
    else
      echo "NO_SUITE_CMD_OR_BUILD_RUN_SH" >&2
      exit 3
    fi
    RUN_SCRIPT="$BUILD_SCRIPT"
    if grep -Eq '(^|[;&|][[:space:]]*)(command[[:space:]]+)?git[[:space:]]+(checkout|reset|clean)\b' "$BUILD_SCRIPT"; then
      echo "WARNING_BUILD_RUN_CONTAINS_REPO_RESET:$BUILD_SCRIPT" >&2
    fi
    if [ "$SANITIZE_BUILD_RUN" = "1" ]; then
      RUN_SCRIPT=/tmp/orig_suite_build_run_sanitized.sh
      : > "$RUN_SCRIPT"
      reset_re='(^|[;&|][[:space:]]*)(command[[:space:]]+)?git[[:space:]]+(checkout|reset|clean)([[:space:]]|$)'
      while IFS= read -r line || [ -n "$line" ]; do
        if [[ "$line" =~ $reset_re ]]; then
          echo "SANITIZED_BUILD_RUN_REMOVED: $line" >&2
          continue
        fi
        printf '%s\n' "$line" >> "$RUN_SCRIPT"
      done < "$BUILD_SCRIPT"
      chmod +x "$RUN_SCRIPT"
    fi
    bash "$RUN_SCRIPT"
  fi
fi
"""
        cmd = [
            *_docker_run_base(docker_network),
            "-e", f"BASE_COMMIT={base_commit}",
            "-e", f"CONTAINER_REPO={container_repo}",
            "-e", f"SUITE_CMD={suite_cmd}",
            "-e", f"SANITIZE_BUILD_RUN={1 if sanitize_build_run else 0}",
            "-e", f"USE_FIX_RUN={1 if use_fix_run else 0}",
            "-v", f"{patch_dir.resolve()}:/patches:ro",
            image,
            "bash", "-lc", inner,
        ]
        t0 = time.monotonic()
        try:
            proc = run_docker_with_cleanup(cmd, capture_output=True, text=False, timeout=timeout)
            rc = proc.returncode
            stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        except FileNotFoundError:
            rc, stdout, stderr = 127, "", "docker not found"
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            rc, stdout, stderr = 124, out, err + "\n[timeout]"
        elapsed_sec = time.monotonic() - t0

        (out_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
        (out_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
        result = {
            "exit_code": rc,
            "runtime_sec": round(elapsed_sec, 3),
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
            "failure_phase": _failure_phase(rc, stdout, stderr),
            "build_run_reset_warning": "WARNING_BUILD_RUN_CONTAINS_REPO_RESET" in stderr,
            "build_run_sanitized": bool((sanitize_build_run and not suite_cmd) and not use_fix_run),
            "build_run_removed_reset": "SANITIZED_BUILD_RUN_REMOVED" in stderr,
            "use_fix_run": bool(use_fix_run),
            "suite_patch_path": _rel(suite_patch_path),
            "candidate_patch_path": _rel(candidate_patch_path),
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(patch_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "build_success.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "original_suite_mutation_scan")
    ap.add_argument("--instances", nargs="*", default=[])
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N selected input instances before applying --limit.",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-mutants", type=int, default=5)
    ap.add_argument(
        "--candidate-sources",
        default="rules,gpt5,qwen3",
        help="Comma-separated: rules,gpt5,qwen3,external",
    )
    ap.add_argument("--mutation-jsonl", type=Path, default=None)
    ap.add_argument("--no-test-patch", action="store_true", help="Do not apply row['test_patch'] as part of the suite")
    ap.add_argument("--suite-cmd", default="", help="Command to run in container repo after patches. If empty, run build_run.sh.")
    ap.add_argument(
        "--no-sanitize-build-run",
        action="store_true",
        help="When using build_run.sh, do not remove git checkout/reset/clean lines before execution.",
    )
    ap.add_argument("--repo-dir-template", default="/home/{project_name}")
    ap.add_argument("--image-namespace", default="dongqa930")
    ap.add_argument("--docker-network", default="", help="Docker network mode for harness containers, e.g. host.")
    ap.add_argument(
        "--use-fix-run",
        action="store_true",
        help="Copy suite.patch to /home/test.patch and candidate.patch to /home/fix.patch, then run fix_run.sh instead of applying patches directly.",
    )
    ap.add_argument("--http-proxy", default="", help="HTTP proxy to pass into Docker containers and git config.")
    ap.add_argument("--https-proxy", default="", help="HTTPS proxy to pass into Docker containers and git config.")
    ap.add_argument("--no-proxy", default="", help="NO_PROXY value to pass into Docker containers.")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--scan-jobs", type=int, default=1, help="Parallel instance jobs for mutation scan.")
    args = ap.parse_args()

    if args.http_proxy:
        os.environ["BRATA_DOCKER_HTTP_PROXY"] = args.http_proxy
    if args.https_proxy:
        os.environ["BRATA_DOCKER_HTTPS_PROXY"] = args.https_proxy
    if args.no_proxy:
        os.environ["BRATA_DOCKER_NO_PROXY"] = args.no_proxy

    selected = set(args.instances or [])
    sources = {x.strip() for x in args.candidate_sources.split(",") if x.strip()}
    external = _load_external_mutations(args.mutation_jsonl)
    rows = _read_jsonl(args.input)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    eligible_rows = [
        row for row in rows
        if not selected or str(row.get("instance_id") or "") in selected
    ]
    skipped_by_offset = min(args.offset, len(eligible_rows)) if args.offset else 0
    selected_rows = eligible_rows[skipped_by_offset:]
    if args.limit:
        selected_rows = selected_rows[:args.limit]

    scan_t0 = time.monotonic()
    indexed_rows = list(enumerate(selected_rows, start=1))
    summary_by_pos: dict[int, dict[str, Any]] = {}
    if args.scan_jobs <= 1:
        for position, row in indexed_rows:
            summary_by_pos[position] = _scan_one_instance(
                row=row,
                position=position,
                args=args,
                sources=sources,
                external=external,
            )
    else:
        print(f"scan_jobs={args.scan_jobs}", flush=True)
        with ThreadPoolExecutor(max_workers=args.scan_jobs) as ex:
            futures = {
                ex.submit(
                    _scan_one_instance,
                    row=row,
                    position=position,
                    args=args,
                    sources=sources,
                    external=external,
                ): position
                for position, row in indexed_rows
            }
            for fut in as_completed(futures):
                position = futures[fut]
                summary_by_pos[position] = fut.result()
    summary = [summary_by_pos[position] for position, _ in indexed_rows if position in summary_by_pos]

    aggregate = {
        "n_instances": len(summary),
        "n_done": sum(1 for r in summary if r.get("status") == "done"),
        "n_golden_failed": sum(1 for r in summary if r.get("status") == "golden_failed"),
        "killed": sum(r.get("aggregate", {}).get("killed", 0) for r in summary),
        "survived": sum(r.get("aggregate", {}).get("survived", 0) for r in summary),
        "invalid": sum(r.get("aggregate", {}).get("invalid", 0) for r in summary),
        "errors": sum(r.get("aggregate", {}).get("errors", 0) for r in summary),
        "runtime_sec": round(time.monotonic() - scan_t0, 3),
        "golden_runtime_sec": round(sum(float(r.get("golden", {}).get("runtime_sec") or 0) for r in summary), 3),
        "candidate_runtime_sec": round(
            sum(float(c.get("runtime_sec") or 0) for r in summary for c in r.get("candidates", [])),
            3,
        ),
        "offset": args.offset,
        "n_skipped_by_offset": skipped_by_offset,
        "scan_jobs": args.scan_jobs,
    }
    report = {"aggregate": aggregate, "instances": summary}
    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "summary.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in summary),
        encoding="utf-8",
    )
    survivors: list[dict[str, Any]] = []
    invalids: list[dict[str, Any]] = []
    for inst in summary:
        base_doc = {
            "instance_id": inst.get("instance_id"),
            "project_name": inst.get("project_name"),
            "docker_image": inst.get("docker_image"),
            "container_repo": inst.get("container_repo"),
            "suite_cmd": inst.get("suite_cmd"),
        }
        for cand in inst.get("candidates", []):
            row = {**base_doc, **cand}
            if cand.get("verdict") == "survived":
                survivors.append(row)
            elif cand.get("verdict") == "invalid":
                invalids.append(row)
    (args.out_dir / "survivors.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in survivors),
        encoding="utf-8",
    )
    (args.out_dir / "invalids.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in invalids),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
