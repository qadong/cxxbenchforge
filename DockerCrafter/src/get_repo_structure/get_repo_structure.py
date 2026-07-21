from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Set


IGNORED_ITEMS: Set[str] = {".git", ".github", "__pycache__", ".vscode", "dist"}
RELEVANT_BUILD_FILENAMES: Set[str] = {
    "CMakeLists.txt",
    "meson.build",
    "Makefile",
    "configure",
    "package.xml",
    "conanfile.py",
    "vcpkg.json",
    "build.sh",
    "build.bat",
}
RELEVANT_BUILD_EXTENSIONS: Set[str] = {
    ".cpp",
    ".c",
    ".hpp",
    ".h",
    ".cxx",
    ".cc",
    ".hh",
    ".hxx",
    ".sln",
    ".vcxproj",
    ".pro",
}


def generate_build_tree_lines(directory: Path, prefix: str = "", ignored: Set[str] | None = None) -> List[str]:
    if ignored is None:
        ignored = IGNORED_ITEMS

    output_lines: List[str] = []
    try:
        items = sorted([item for item in directory.iterdir() if item.name not in ignored])
    except FileNotFoundError:
        return []

    renderable_children = []
    for item in items:
        if item.is_file():
            if item.name in RELEVANT_BUILD_FILENAMES or item.suffix in RELEVANT_BUILD_EXTENSIONS:
                renderable_children.append({"node": item, "subtree_lines": None})
        elif item.is_dir():
            subtree_lines = generate_build_tree_lines(item, "", ignored)
            if subtree_lines:
                renderable_children.append({"node": item, "subtree_lines": subtree_lines})

    for i, child_info in enumerate(renderable_children):
        node = child_info["node"]
        is_last = i == len(renderable_children) - 1
        connector = "└── " if is_last else "├── "
        output_lines.append(f"{prefix}{connector}{node.name}")
        if node.is_dir() and child_info["subtree_lines"]:
            new_prefix = prefix + ("    " if is_last else "│   ")
            for line in child_info["subtree_lines"]:
                output_lines.append(f"{new_prefix}{line}")
    return output_lines


def get_remote_repo_structure(repo_url: str) -> Optional[str]:
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, temp_dir],
                check=True,
                capture_output=True,
                text=True,
            )
            root_path = Path(temp_dir)
            structure_title = f"📂 {os.path.basename(repo_url).replace('.git', '')} (远程仓库)"
            tree_lines = generate_build_tree_lines(root_path)
            return "\n".join([structure_title] + tree_lines)
        except Exception:
            return None


def get_local_repo_structure(local_path: str) -> Optional[str]:
    root_path = Path(local_path)
    if not root_path.is_dir():
        return None
    try:
        structure_title = f"📂 {root_path.name} (构建相关结构)"
        tree_lines = generate_build_tree_lines(root_path)
        return "\n".join([structure_title] + tree_lines)
    except Exception:
        return None
