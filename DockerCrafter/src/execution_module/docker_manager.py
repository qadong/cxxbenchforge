from __future__ import annotations

import logging
import os
import subprocess
from typing import Any

import docker

from config import format_image_tag
from .models import BuildResult


def build_docker_image(project_dir: str) -> bool:
    result = subprocess.run(["docker", "build", "--network=host", project_dir], capture_output=False, text=True, check=False)
    return result.returncode == 0


def build_image(
    project_dir: str,
    *,
    dockerfile: str | None = None,
    image_tag: str | None = None,
    network_mode: str = "host",
    forcerm: bool = True,
) -> BuildResult:
    logger = logging.getLogger(__name__)
    client = docker.APIClient(base_url="unix://var/run/docker.sock")
    dockerfile_path = _resolve_dockerfile_for_build_context(project_dir, dockerfile)

    try:
        response = client.build(
            path=project_dir,
            dockerfile=dockerfile_path,
            decode=True,
            forcerm=forcerm,
            tag=image_tag,
            network_mode=network_mode,
            use_config_proxy=False,
        )
        raw_chunks: list[dict[str, Any]] = []
        log_lines: list[str] = []
        built_image_id: str | None = None

        for chunk in response:
            raw_chunks.append(chunk)
            if "stream" in chunk and chunk["stream"].strip():
                line = chunk["stream"].rstrip()
                logger.info(line)
                log_lines.append(line)
            if "aux" in chunk and isinstance(chunk["aux"], dict):
                built_image_id = chunk["aux"].get("ID") or built_image_id
            if "errorDetail" in chunk:
                message = chunk["errorDetail"].get("message", "docker build failed")
                return BuildResult(
                    success=False,
                    image_tag=image_tag,
                    image_id=built_image_id,
                    logs="\n".join(log_lines),
                    error_message=message,
                    raw_chunks=raw_chunks,
                )
            if "message" in chunk and "dockerfile parse error" in chunk["message"].lower():
                return BuildResult(
                    success=False,
                    image_tag=image_tag,
                    image_id=built_image_id,
                    logs="\n".join(log_lines),
                    error_message=chunk["message"],
                    raw_chunks=raw_chunks,
                )

        return BuildResult(
            success=True,
            image_tag=image_tag,
            image_id=built_image_id,
            logs="\n".join(log_lines),
            raw_chunks=raw_chunks,
        )
    except Exception as exc:
        return BuildResult(
            success=False,
            image_tag=image_tag,
            logs="",
            error_message=str(exc),
        )
    finally:
        try:
            client.prune_images(filters={"dangling": True})
        except Exception:
            pass


def build_docker_image_by_api(project_dir: str, swebench_instance=None):
    image_tag = None
    if swebench_instance is not None:
        project_name = getattr(swebench_instance, "project_name", os.path.basename(project_dir))
        pull_number = getattr(swebench_instance, "pull_number", "latest")
        image_tag = format_image_tag(project_name, pull_number)
    result = build_image(project_dir, image_tag=image_tag)
    if swebench_instance is None:
        return result.success, (result.logs if result.success else result.error_message or result.logs)
    return result.success, (result.logs if result.success else result.error_message or result.logs), result.image_tag


def _resolve_dockerfile_for_build_context(project_dir: str, dockerfile: str | None) -> str:
    project_dir_abs = os.path.abspath(project_dir)
    dockerfile_candidate = dockerfile or os.path.join(project_dir_abs, "Dockerfile")
    dockerfile_abs = os.path.abspath(dockerfile_candidate)

    # Docker API expects the Dockerfile path relative to the build context.
    if os.path.commonpath([project_dir_abs, dockerfile_abs]) == project_dir_abs:
        return os.path.relpath(dockerfile_abs, project_dir_abs)

    return dockerfile_candidate
