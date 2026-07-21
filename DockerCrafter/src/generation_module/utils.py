import os
import re
import shlex
import logging

def extract_dockerfile_content(text):
    pattern = r"```\s*docker(?:file)?\s*\n(.*?)\n```"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None
    


def save_dockerfile(project_dir, dockerfile_content):
    logger = logging.getLogger(__name__)
    if not os.path.exists(project_dir):
        os.mkdir(project_dir)
    dockerfile_content = sanitize_dockerfile_content(dockerfile_content)
    with open(os.path.join(project_dir, 'Dockerfile'), 'w') as f:
        f.write(dockerfile_content)
    
    logger.info(f"Dockerfile generated successfully in {project_dir}")


def save_patch_files(project_dir, fix_patch_content=None, test_patch_content=None):
    logger = logging.getLogger(__name__)
    if not os.path.exists(project_dir):
        os.mkdir(project_dir)

    if fix_patch_content is not None:
        with open(os.path.join(project_dir, 'fix.patch'), 'w', encoding='utf-8') as f:
            f.write(fix_patch_content)
        logger.info(f"fix.patch generated successfully in {project_dir}")

    if test_patch_content is not None:
        with open(os.path.join(project_dir, 'test.patch'), 'w', encoding='utf-8') as f:
            f.write(test_patch_content)
        logger.info(f"test.patch generated successfully in {project_dir}")

def resave_dockerfile(dockerfile_path, dockerfile_content):
    logger = logging.getLogger(__name__)
    dockerfile_content = sanitize_dockerfile_content(dockerfile_content)
    with open(dockerfile_path, 'w') as f:
        f.write(dockerfile_content)
        logger.info(f"Dockerfile modified successfully")


def sanitize_dockerfile_content(dockerfile_content):
    dockerfile_content = _sanitize_run_cat_heredocs(dockerfile_content)
    dockerfile_content = _sanitize_unneeded_common_packages(dockerfile_content)
    dockerfile_content = re.sub(
        r"(?im)(apt-get\s+update\s*&&\s*)apt-get\s+upgrade\s+-y\s*&&\s*",
        r"\1",
        dockerfile_content,
    )
    dockerfile_content = re.sub(
        r"(?im)(apt\s+update\s*&&\s*)apt\s+upgrade\s+-y\s*&&\s*",
        r"\1",
        dockerfile_content,
    )
    dockerfile_content = re.sub(
        r"(?im)\s*&&\s*apt-get\s+upgrade\s+-y(?=\s*(?:&&|;|\\|\n))",
        "",
        dockerfile_content,
    )
    dockerfile_content = re.sub(
        r"(?im)\s*;\s*apt-get\s+upgrade\s+-y(?=\s*(?:&&|;|\\|\n))",
        "",
        dockerfile_content,
    )
    return dockerfile_content


def _sanitize_unneeded_common_packages(dockerfile_content):
    if "add-apt-repository" in dockerfile_content:
        return dockerfile_content
    return re.sub(r"(?im)^[ \t]*software-properties-common[ \t]*\\?[ \t]*\n", "", dockerfile_content)


def _sanitize_run_cat_heredocs(dockerfile_content):
    patterns = [
        re.compile(
            r"RUN\s+cat\s*>\s*(?P<path>\S+)\s*<<\s*(?P<quote>['\"]?)(?P<delim>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)\n(?P<content>.*?)\n(?P=delim)",
            re.DOTALL,
        ),
        re.compile(
            r"RUN\s+cat\s*<<\s*(?P<quote>['\"]?)(?P<delim>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)\s*>\s*(?P<path>\S+)\n(?P<content>.*?)\n(?P=delim)",
            re.DOTALL,
        ),
    ]

    def replace(match):
        path = match.group("path")
        content = match.group("content")
        lines = content.splitlines()
        if not lines:
            return f"RUN : > {path}"
        quoted_lines = " ".join(shlex.quote(line) for line in lines)
        return f"RUN printf '%s\\n' {quoted_lines} > {path}"

    for pattern in patterns:
        dockerfile_content = pattern.sub(replace, dockerfile_content)
    return dockerfile_content


def extract_documented_ubuntu_dependencies(project_path, ubuntu_version="22.04"):
    candidate_paths = []
    candidate_names = (
        "README.md",
        "README.txt",
        "README",
        "INSTALL.md",
        "INSTALL.txt",
        "INSTALL",
        "CONTRIBUTING.md",
        "docs/installation.md",
        "docs/setup.md",
    )
    for relative_path in candidate_names:
        full_path = os.path.join(project_path, relative_path)
        if os.path.exists(full_path):
            candidate_paths.append(full_path)

    blocks = []
    packages = []
    normalized_version = str(ubuntu_version or "").strip()
    short_version = normalized_version.split(".")[0] if normalized_version else ""

    for doc_path in candidate_paths:
        try:
            with open(doc_path, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue

        for match in re.finditer(r"```(?:bash|sh)?\s*(.*?)```", content, re.DOTALL | re.IGNORECASE):
            block = match.group(1).strip()
            if "apt-get install" not in block and "apt install" not in block:
                continue

            prefix = content[max(0, match.start() - 800):match.start()]
            lowered_prefix = prefix.lower()
            version_match = (
                (normalized_version and normalized_version in lowered_prefix)
                or (short_version and short_version in lowered_prefix)
            )
            ubuntu_match = "ubuntu" in lowered_prefix or "debian" in lowered_prefix or "mint" in lowered_prefix

            if not version_match and not ubuntu_match:
                continue

            blocks.append(
                {
                    "source": os.path.relpath(doc_path, project_path),
                    "context": prefix[-240:],
                    "block": block,
                }
            )
            packages.extend(_extract_apt_packages(block))

    deduped_packages = list(dict.fromkeys(packages))
    return {
        "packages": deduped_packages,
        "blocks": blocks,
    }


def extract_missing_dependency_evidence(error_message: str):
    text = error_message or ""
    evidence = {
        "missing_configs": [],
        "missing_find_modules": [],
        "missing_headers": [],
        "missing_commands": [],
        "raw_lines": [],
    }
    if not text:
        return evidence

    raw_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(raw_lines) < 20 and (
            "Could not find a package configuration file provided by" in stripped
            or "Find" in stripped and ".cmake" in stripped
            or "fatal error:" in stripped
            or "No such file or directory" in stripped
            or "command not found" in stripped
        ):
            raw_lines.append(stripped)

    evidence["missing_configs"] = list(
        dict.fromkeys(
            re.findall(r"Could not find a package configuration file provided by\s+\"?([A-Za-z0-9_+.\-:]+)\"?", text)
        )
    )
    evidence["missing_find_modules"] = list(
        dict.fromkeys(re.findall(r"(Find[A-Za-z0-9_+.\-]+\.cmake)", text))
    )
    evidence["missing_headers"] = list(
        dict.fromkeys(re.findall(r"fatal error:\s*([A-Za-z0-9_./+\-]+):\s*No such file or directory", text))
    )
    evidence["missing_commands"] = list(
        dict.fromkeys(re.findall(r"(/bin/sh: \d+: )?([A-Za-z0-9_.+\-]+): command not found", text))
    )
    evidence["missing_commands"] = [item[-1] if isinstance(item, tuple) else item for item in evidence["missing_commands"]]
    evidence["raw_lines"] = raw_lines
    return evidence


def format_documented_dependency_context(project_path, ubuntu_version="22.04"):
    dependency_context = extract_documented_ubuntu_dependencies(project_path, ubuntu_version)
    if not dependency_context["blocks"]:
        return ""

    parts = []
    if dependency_context["packages"]:
        parts.append(
            "Documented Ubuntu packages:\n" + ", ".join(dependency_context["packages"][:80])
        )
    for block in dependency_context["blocks"][:3]:
        parts.append(
            f"Source: {block['source']}\nContext: {block['context'].strip()}\n```bash\n{block['block']}\n```"
        )
    return "\n\n".join(parts)


def _extract_apt_packages(block: str):
    merged_lines = []
    current = ""
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        current += line
        merged_lines.append(current.strip())
        current = ""
    if current:
        merged_lines.append(current.strip())

    packages = []
    for line in merged_lines:
        if "apt-get install" not in line and "apt install" not in line:
            continue
        sanitized = line.replace("&&", " ").replace(";", " ")
        tokens = shlex.split(sanitized)
        seen_install = False
        for token in tokens:
            if token in {"apt", "apt-get"}:
                continue
            if token == "install":
                seen_install = True
                continue
            if not seen_install:
                continue
            if token.startswith("-"):
                continue
            if token in {"sudo", "rm", "rustup"}:
                continue
            packages.append(token)
    return packages


    
