"""
从模型生成的 unified diff 中移除「自造 reproduce / 测试脚手架」文件对应的文件块，
减轻 git apply corrupt、避免把无关文件打进仓库。

规则（针对路径，默认看 diff 中 b/ 侧路径）：
  - 路径任一段名以 reproduce 开头（如 reproduce.cpp、reproduce_main.cpp）
  - 路径任一段名为 tests / test / unittest / unittests（常见测试目录）
  - 路径任一段名以 test_ 开头（如 test_update_bug/）
  - 路径任一段名为 doctest（doctest 测试框架树）
  - 文件名以 test 开头（test*，如 test.cpp、test_issue）
  - 文件名符合 *_test.<ext> 或以 _test 结尾

test_patch / golden_patch 不要走此过滤；用于 gpt5_patch、qwen3_patch、sweagent predictions 等模型 patch。
"""
from __future__ import annotations

import os
import re
from typing import Any


def _parse_diff_git_line(line: str) -> tuple[str, str] | None:
    """解析 `diff --git a/... b/...` 非引号形式，返回 (path_a, path_b)。"""
    line = line.rstrip("\n\r")
    if not line.startswith("diff --git "):
        return None
    s = line[len("diff --git ") :]
    if s.startswith('"'):
        return None
    idx = s.find(" b/")
    if idx == -1:
        return None
    if not s.startswith("a/"):
        return None
    path_a = s[2:idx]
    path_b = s[idx + 3 :]
    if path_b.startswith("b/"):
        path_b = path_b[2:]
    return path_a, path_b


def should_drop_model_patch_path(path: str) -> bool:
    """
    是否应丢弃该路径对应的文件块（模型自造 reproduce / test 脚手架）。
    """
    path = path.replace("\\", "/").strip()
    if path.startswith(("a/", "b/")):
        path = path[2:]
    parts = [p for p in path.split("/") if p]
    if not parts:
        return False
    base = parts[-1]

    # reproduce* / 测试目录 / doctest 框架 / test_* 脚手架目录
    _TEST_DIR_SEGMENTS = frozenset({"tests", "test", "unittest", "unittests"})
    for seg in parts:
        sl = seg.lower()
        if sl.startswith("reproduce"):
            return True
        if sl in _TEST_DIR_SEGMENTS:
            return True
        if sl.startswith("test_"):
            return True
        if sl == "doctest":
            return True

    bl = base.lower()
    if bl.startswith("reproduce"):
        return True

    # test*：文件名以 test 开头
    if bl.startswith("test"):
        return True

    # *_test / *_test.ext
    if re.search(r"_test\.[a-zA-Z0-9]+$", bl) or bl.endswith("_test"):
        return True

    return False


def filter_model_generated_patch(patch: str) -> str:
    """
    从完整 unified diff 字符串中删除命中 should_drop_model_patch_path 的文件块。
    无法解析的 diff --git 行保留原样，避免误删。
    """
    if not (patch or "").strip():
        return patch
    text = patch.replace("\r\n", "\n")
    parts = re.split(r"(?=^diff --git )", text, flags=re.MULTILINE)
    kept: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("diff --git "):
            first_line = part.split("\n", 1)[0]
            parsed = _parse_diff_git_line(first_line)
            if parsed is None:
                kept.append(part)
                continue
            _pa, path_b = parsed
            if should_drop_model_patch_path(path_b):
                continue
            kept.append(part)
        else:
            if part.strip():
                kept.append(part)
    return "".join(kept)
