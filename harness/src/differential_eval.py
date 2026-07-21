"""
Differential evaluation: same T* under golden fix (G) vs candidate patch (P).

**Apply 顺序（重要）**：只打 **fix（golden 或 candidate）+ extra_test**，**不打** 实例自带的 ``test.patch``。
``extra_test.patch`` 由 PBT agent 相对镜像基线生成；若先打 ``test.patch`` 再打 ``extra``，工作区与 diff 语义不一致。

- **Host 模式**：临时 ``git clone`` + ``git apply``（仅 fix + extra_test），再执行 ``test_cmd``。
- **容器模式**：``docker run`` 挂载补丁目录，在镜像内 **仅** ``fix.patch`` → ``extra_test.patch``，再执行 ``test_cmd``。
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from typing import Any, Optional

from .norm_obs import (
    normalize_observation,
    observation_indicates_patch_apply_failure,
    observations_match,
)


def _use_fix_run() -> bool:
    return os.environ.get("BRATA_USE_FIX_RUN", "").strip().lower() in {"1", "true", "yes", "on"}


def _fix_run_repo_compat_inner() -> str:
    return (
        'if [ -f /home/fix_run.sh ] && grep -q "cd /home/rapidjson" /home/fix_run.sh; then '
        "  sed -i 's#^\\./unittest$#./bin/unittest#' /home/fix_run.sh; "
        "fi; "
    )


def _clean_repo_inner(repo_expr: str) -> str:
    return (
        f"cd {repo_expr}; "
        "git reset --hard HEAD >/dev/null 2>&1 || true; "
        "git clean -fdx >/dev/null 2>&1 || true; "
    )


def _resolve_path(base: str, p: str) -> str:
    if os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(base, p))


def _write_patches(
    tmp: str,
    test_patch: str,
    fix_patch: str,
    extra_test_patch: str,
) -> tuple[str, str, str]:
    tp = os.path.join(tmp, "test.patch")
    fp = os.path.join(tmp, "fix.patch")
    ep = os.path.join(tmp, "extra_test.patch")
    with open(tp, "w", encoding="utf-8") as f:
        f.write(test_patch or "")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(fix_patch or "")
    with open(ep, "w", encoding="utf-8") as f:
        f.write(extra_test_patch or "")
    return tp, fp, ep


def _apply_fix_and_extra(repo: str, fix_path: str, extra_path: str) -> None:
    """仅应用 golden/candidate 与 extra_test（与 PBT 生成的 extra 语义一致，不包含实例 test.patch）。"""
    for label, path in [("fix", fix_path), ("extra", extra_path)]:
        if not os.path.isfile(path):
            continue
        if os.path.getsize(path) == 0:
            continue
        r = subprocess.run(
            ["git", "apply", "--ignore-space-change", "--ignore-whitespace", "--whitespace=nowarn", path],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"git apply failed ({label}): {r.stderr}")


def _run_test_cmd(
    repo: str,
    test_cmd: str,
    extra_env: Optional[dict[str, str]] = None,
    timeout: Optional[int] = None,
) -> tuple[int, str, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    t = timeout if timeout is not None else int(os.environ.get("BRATA_PBT_MAX_DIFFERENTIAL_TIME", "3600"))
    r = subprocess.run(
        test_cmd,
        shell=True,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=max(1, t),
        env=env,
    )
    return r.returncode, r.stdout or "", r.stderr or ""


def _run_differential_track_docker(
    tmp_parent: str,
    *,
    test_patch: str,
    fix_patch: str,
    extra_test_patch: str,
    docker_image: str,
    container_repo: str,
    test_cmd: str,
    timeout: int,
) -> dict[str, Any]:
    """在数据集镜像内 apply（顺序与宿主一致），再在 ``container_repo`` 下执行 ``test_cmd``。"""
    _write_patches(tmp_parent, test_patch, fix_patch, extra_test_patch)
    patch_dir = os.path.abspath(tmp_parent)
    vol = f"{patch_dir}:/brata_patches:ro"
    cr = shlex.quote(container_repo.strip())
    tc = test_cmd.strip()
    if _use_fix_run():
        inner = (
            "set -euo pipefail; "
            "rm -f /home/fix.patch /home/test.patch; "
            'if [ -f /brata_patches/fix.patch ] && [ -s /brata_patches/fix.patch ]; then cp /brata_patches/fix.patch /home/fix.patch; fi; '
            'if [ -f /brata_patches/extra_test.patch ] && [ -s /brata_patches/extra_test.patch ]; then cp /brata_patches/extra_test.patch /home/test.patch; fi; '
            f"{_clean_repo_inner(cr)}"
            'if [ ! -f /home/fix_run.sh ]; then echo "BRATA_FIX_RUN_MISSING" >&2; exit 3; fi; '
            f"{_fix_run_repo_compat_inner()}"
            "bash /home/fix_run.sh"
        )
    else:
        inner = (
            f"set -euo pipefail; cd {cr}; "
            "git reset --hard HEAD >/dev/null 2>&1 || true; "
            "git clean -fdx >/dev/null 2>&1 || true; "
            # 不打 test.patch：与 agent 侧 extra_test（相对镜像基线）一致
            "for p in /brata_patches/fix.patch /brata_patches/extra_test.patch; do "
            '  if [ -f "$p" ] && [ -s "$p" ]; then '
            "    git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn \"$p\" || exit 2; "
            "  fi; "
            "done; "
            f"cd {cr}; {tc}"
        )
    dr = ["docker", "run", "--rm", "-v", vol, docker_image, "bash", "-lc", inner]
    try:
        r = subprocess.run(
            dr,
            capture_output=True,
            text=True,
            timeout=max(1, timeout),
        )
        return normalize_observation(r.stdout or "", r.stderr or "", r.returncode)
    except subprocess.TimeoutExpired as e:
        out = e.stdout or "" if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return normalize_observation(out, err + "\n[timeout]", 124)


def run_differential_evaluation(
    *,
    project_root: str,
    repo_url: str,
    base_commit: str,
    test_patch: str,
    golden_patch: str,
    extra_test_patch: str,
    candidate_patch_path: Optional[str],
    candidate_patch_content: Optional[str] = None,
    test_cmd: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
    test_timeout: Optional[int] = None,
    docker_image: Optional[str] = None,
    container_repo: Optional[str] = None,
) -> dict[str, Any]:
    """
    G/P 各跑一条轨道，对输出做 NormObs 后比较。

    **不在此函数中应用 ``test_patch``**（仅 golden/candidate + ``extra_test_patch``），与 PBT 产物语义一致。

    candidate_patch: 磁盘路径或 ``candidate_patch_content`` 字符串。
    test_cmd: apply 之后执行的 shell（默认 ``DIFFERENTIAL_TEST_CMD``）。
    若 **同时** 提供非空的 ``docker_image`` 与 ``container_repo``，则在容器内 apply + 测试；
    否则在宿主临时 clone 的仓库根目录执行（``repo_url`` / ``base_commit`` 必填且用于 clone）。
    extra_env: 仅作用于宿主模式的测试子进程。
    test_timeout: 每条轨道测试子进程超时秒数。
    """
    cmd = test_cmd or os.environ.get("DIFFERENTIAL_TEST_CMD", "").strip()
    if not cmd:
        return {
            "status": "skipped",
            "reason": "no_test_cmd",
            "hint": "Set DIFFERENTIAL_TEST_CMD or pass test_cmd",
        }

    p_content: Optional[str] = None
    if candidate_patch_content is not None:
        p_content = candidate_patch_content
    elif candidate_patch_path and os.path.isfile(candidate_patch_path):
        with open(candidate_patch_path, "r", encoding="utf-8", errors="replace") as f:
            p_content = f.read()
    elif candidate_patch_path:
        resolved = _resolve_path(project_root, candidate_patch_path)
        if os.path.isfile(resolved):
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                p_content = f.read()

    if not p_content or not p_content.strip():
        return {"status": "skipped", "reason": "no_candidate_patch"}

    use_docker = bool((docker_image or "").strip() and (container_repo or "").strip())
    t = test_timeout if test_timeout is not None else int(
        os.environ.get("BRATA_PBT_MAX_DIFFERENTIAL_TIME", "3600")
    )

    def run_track(fix_patch: str, label: str) -> dict[str, Any]:
        tmp_parent = tempfile.mkdtemp(prefix="brata_diff_")
        try:
            if use_docker:
                try:
                    return _run_differential_track_docker(
                        tmp_parent,
                        test_patch=test_patch,
                        fix_patch=fix_patch,
                        extra_test_patch=extra_test_patch,
                        docker_image=(docker_image or "").strip(),
                        container_repo=(container_repo or "").strip(),
                        test_cmd=cmd,
                        timeout=t,
                    )
                except Exception as e:
                    return {"status": "error", "track": label, "error": str(e)}
            else:
                repo = os.path.join(tmp_parent, "repo")
                subprocess.run(
                    ["git", "clone", repo_url, repo],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "checkout", "-f", base_commit],
                    cwd=repo,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "reset", "--hard", "HEAD"],
                    cwd=repo,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "clean", "-fdx"],
                    cwd=repo,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                _, ffile, efile = _write_patches(tmp_parent, test_patch, fix_patch, extra_test_patch)
                _apply_fix_and_extra(repo, ffile, efile)
                code, out, err = _run_test_cmd(repo, cmd, extra_env=extra_env, timeout=t)
                return normalize_observation(out, err, code)
        except Exception as e:
            return {"status": "error", "track": label, "error": str(e)}
        finally:
            shutil.rmtree(tmp_parent, ignore_errors=True)

    try:
        obs_g = run_track(golden_patch, "G")
        if isinstance(obs_g, dict) and obs_g.get("status") == "error":
            return {"status": "error", "track": "G", "detail": obs_g}
        obs_p = run_track(p_content, "P")
        if isinstance(obs_p, dict) and obs_p.get("status") == "error":
            return {"status": "error", "track": "P", "detail": obs_p}

        match = observations_match(obs_g, obs_p)
        # 双轨在 git apply 阶段以同一错误退出时，NormObs 会「相等」，但并非测试语义上的一致。
        both_patch_infra = observation_indicates_patch_apply_failure(
            obs_g
        ) and observation_indicates_patch_apply_failure(obs_p)
        vacuous_match = bool(match and both_patch_infra)
        if vacuous_match:
            match = False

        out: dict[str, Any] = {
            "status": "compared",
            "match": match,
            "norm_obs_g": obs_g,
            "norm_obs_p": obs_p,
            "backend": "docker" if use_docker else "host",
            "apply_policy": "fix_then_extra_no_test_patch",
        }
        if vacuous_match:
            out["vacuous_match"] = True
            out["reason"] = (
                "both_tracks_identical_patch_apply_failure; tests were not reached — "
                "fix extra_test_patch / golden / candidate patch format"
            )
        return out
    except Exception as e:
        return {"status": "error", "reason": str(e)}
