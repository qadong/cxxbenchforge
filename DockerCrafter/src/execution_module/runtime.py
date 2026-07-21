from __future__ import annotations

import io
import tarfile

import docker
from docker.errors import APIError

from .models import CollectedArtifact, ContainerRunResult, DebugSession


def create_debug_container(
    image_tag: str,
    *,
    command: str = "sleep infinity",
    workdir: str | None = None,
    network_mode: str = "host",
    environment: dict[str, str] | None = None,
    name: str | None = None,
) -> DebugSession:
    client = docker.from_env()
    merged_environment = _merge_environment(environment)
    container = client.containers.run(
        image=image_tag,
        command=command,
        detach=True,
        auto_remove=False,
        tty=True,
        stdin_open=True,
        working_dir=workdir,
        network_mode=network_mode,
        environment=merged_environment or None,
        name=name,
    )
    return DebugSession(
        image_tag=image_tag,
        container_id=container.id,
        workdir=workdir,
    )


def attach_debug_session(
    container_id: str,
    *,
    image_tag: str | None = None,
    workdir: str | None = None,
) -> DebugSession:
    client = docker.from_env()
    container = client.containers.get(container_id)
    container_workdir = workdir
    if container_workdir is None:
        container_workdir = container.attrs.get("Config", {}).get("WorkingDir") or None
    container_image = image_tag
    if container_image is None:
        image_tags = container.image.tags
        container_image = image_tags[0] if image_tags else container.image.id
    return DebugSession(
        image_tag=container_image,
        container_id=container.id,
        workdir=container_workdir,
        metadata={
            "name": container.name,
            "status": container.status,
        },
    )


def exec_in_container(
    session: DebugSession,
    command: str,
    *,
    workdir: str | None = None,
    environment: dict[str, str] | None = None,
) -> ContainerRunResult:
    client = docker.from_env()
    container = client.containers.get(session.container_id)
    merged_environment = _merge_environment(environment)
    exec_result = container.exec_run(
        cmd=["/bin/bash", "-lc", command],
        workdir=workdir or session.workdir,
        environment=merged_environment or None,
        stdout=True,
        stderr=True,
        demux=True,
    )
    stdout_bytes, stderr_bytes = exec_result.output if isinstance(exec_result.output, tuple) else (exec_result.output, b"")
    stdout = (stdout_bytes or b"").decode("utf-8", errors="ignore")
    stderr = (stderr_bytes or b"").decode("utf-8", errors="ignore")
    combined = stdout + (("\n" + stderr) if stderr else "")
    return ContainerRunResult(
        success=exec_result.exit_code == 0,
        container_id=container.id,
        command=command,
        exit_code=exec_result.exit_code,
        stdout=stdout,
        stderr=stderr,
        combined_output=combined,
        preserved=True,
    )


def collect_artifacts(session: DebugSession, paths: list[str]) -> list[CollectedArtifact]:
    client = docker.from_env()
    container = client.containers.get(session.container_id)
    artifacts: list[CollectedArtifact] = []
    for path in paths:
        try:
            stream, _ = container.get_archive(path)
            buffer = io.BytesIO(b"".join(stream))
            with tarfile.open(fileobj=buffer) as tar:
                members = tar.getmembers()
                if not members:
                    artifacts.append(CollectedArtifact(path=path, error_message="artifact archive was empty"))
                    continue
                extracted = tar.extractfile(members[0])
                content = extracted.read().decode("utf-8", errors="ignore") if extracted else ""
                artifacts.append(CollectedArtifact(path=path, content=content))
        except APIError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404 or "Could not find the file" in str(exc):
                artifacts.append(CollectedArtifact(path=path, content=None, error_message=None))
                continue
            artifacts.append(CollectedArtifact(path=path, error_message=str(exc)))
        except Exception as exc:
            artifacts.append(CollectedArtifact(path=path, error_message=str(exc)))
    session.artifacts.extend(artifacts)
    return artifacts


def stop_and_remove_container(session: DebugSession) -> None:
    client = docker.from_env()
    container = client.containers.get(session.container_id)
    try:
        container.stop(timeout=2)
    except Exception:
        pass
    try:
        container.remove(force=True)
    except Exception:
        pass


def commit_container_to_image(session: DebugSession, image_tag: str) -> str:
    client = docker.from_env()
    container = client.containers.get(session.container_id)
    repository, tag = _split_image_tag(image_tag)
    image = container.commit(repository=repository, tag=tag)
    return image.id


def remove_image(image_tag: str | None, *, force: bool = True) -> bool:
    if not image_tag:
        return False
    client = docker.from_env()
    try:
        client.images.remove(image=image_tag, force=force)
        return True
    except Exception:
        return False


def _split_image_tag(image_tag: str) -> tuple[str, str]:
    if ":" in image_tag.rsplit("/", 1)[-1]:
        repository, tag = image_tag.rsplit(":", 1)
        return repository, tag
    return image_tag, "latest"


def _merge_environment(environment: dict[str, str] | None) -> dict[str, str]:
    return dict(environment or {})
