from __future__ import annotations

import subprocess
import tempfile
import time
import os
from pathlib import Path
from typing import Any


BRATA_CLEANUP_LABEL = "brata.cleanup=1"
_DOCKER_CLIENT: Any | None = None


def _docker_client() -> Any | None:
    """Return a cached Docker SDK client when docker-py is installed."""
    global _DOCKER_CLIENT
    if os.environ.get("BRATA_DOCKER_BACKEND", "sdk").lower() == "cli":
        return None
    if _DOCKER_CLIENT is not None:
        return _DOCKER_CLIENT
    try:
        import docker  # type: ignore[import-not-found]
    except ImportError:
        return None
    timeout = int(os.environ.get("BRATA_DOCKER_CLIENT_TIMEOUT", "600"))
    max_pool_size = int(os.environ.get("BRATA_DOCKER_MAX_POOL_SIZE", "256"))
    _DOCKER_CLIENT = docker.from_env(timeout=timeout, max_pool_size=max_pool_size)
    return _DOCKER_CLIENT


def _split_volume(spec: str) -> tuple[str, dict[str, str]]:
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"invalid docker volume spec: {spec!r}")
    host = parts[0]
    bind = parts[1]
    mode = parts[2] if len(parts) >= 3 else "rw"
    return host, {"bind": bind, "mode": mode}


def _parse_docker_run(cmd: list[str]) -> dict[str, Any]:
    if len(cmd) < 4 or cmd[0] != "docker" or cmd[1] != "run":
        raise ValueError("only docker run commands are supported")
    env: dict[str, str] = {}
    volumes: dict[str, dict[str, str]] = {}
    labels: dict[str, str] = {"brata.cleanup": "1"}
    network = None
    mem_limit = None
    nano_cpus = None
    remove = False
    image = ""
    command: list[str] = []

    i = 2
    while i < len(cmd):
        arg = cmd[i]
        if arg == "--rm":
            remove = True
            i += 1
        elif arg in {"--network", "--net"}:
            network = cmd[i + 1]
            i += 2
        elif arg == "--memory":
            mem_limit = cmd[i + 1]
            i += 2
        elif arg == "--cpus":
            nano_cpus = int(float(cmd[i + 1]) * 1_000_000_000)
            i += 2
        elif arg in {"-e", "--env"}:
            key, _, value = cmd[i + 1].partition("=")
            env[key] = value
            i += 2
        elif arg in {"-v", "--volume"}:
            host, bind = _split_volume(cmd[i + 1])
            volumes[host] = bind
            i += 2
        elif arg == "--label":
            key, _, value = cmd[i + 1].partition("=")
            labels[key] = value or "1"
            i += 2
        elif arg == "--cidfile":
            # SDK returns the id directly; cidfile is only needed by CLI fallback.
            i += 2
        elif arg.startswith("-"):
            raise ValueError(f"unsupported docker run option for SDK backend: {arg}")
        else:
            image = arg
            command = cmd[i + 1 :]
            break
    if not image:
        raise ValueError("docker run command has no image")
    return {
        "image": image,
        "command": command,
        "environment": env,
        "volumes": volumes,
        "labels": labels,
        "network": network,
        "mem_limit": mem_limit,
        "nano_cpus": nano_cpus,
        "remove": remove,
    }


def _decode_logs(data: bytes, text: bool) -> bytes | str:
    if text:
        return data.decode("utf-8", errors="replace")
    return data


def _completed_error(cmd: list[str], exc: BaseException, text: bool) -> subprocess.CompletedProcess[Any]:
    msg = f"docker sdk error: {exc}\n"
    payload: str | bytes = msg if text else msg.encode("utf-8", errors="replace")
    return subprocess.CompletedProcess(args=cmd, returncode=125, stdout="" if text else b"", stderr=payload)


def _with_cidfile(cmd: list[str], cidfile: Path) -> list[str]:
    if len(cmd) >= 2 and cmd[0] == "docker" and cmd[1] == "run":
        return [
            *cmd[:2],
            "--cidfile",
            str(cidfile),
            "--label",
            BRATA_CLEANUP_LABEL,
            *cmd[2:],
        ]
    return cmd


def _docker_env(kwargs: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    user_env = kwargs.get("env")
    if user_env:
        env.update(user_env)
    env.setdefault("DOCKER_CLIENT_TIMEOUT", os.environ.get("BRATA_DOCKER_CLIENT_TIMEOUT", "600"))
    env.setdefault("COMPOSE_HTTP_TIMEOUT", os.environ.get("BRATA_DOCKER_CLIENT_TIMEOUT", "600"))
    return env


def _read_cid(cidfile: Path) -> str:
    try:
        return cidfile.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _cleanup_container(cidfile: Path) -> None:
    # Docker can create the container just before the Python process is
    # interrupted. Give cidfile a short window to appear before giving up.
    cid = ""
    for _ in range(10):
        cid = _read_cid(cidfile)
        if cid:
            break
        time.sleep(0.1)
    if not cid:
        return
    subprocess.run(
        ["docker", "rm", "-f", cid],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )


def cleanup_created_brata_containers() -> None:
    """Remove stale Created containers created through this helper."""
    if os.environ.get("BRATA_DOCKER_CLEANUP_CREATED", "1").lower() in {"0", "false", "no"}:
        return
    client = _docker_client()
    if client is not None:
        try:
            containers = client.containers.list(
                all=True,
                filters={"label": BRATA_CLEANUP_LABEL, "status": "created"},
            )
            for container in containers:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            return
        except Exception:
            pass
    try:
        ps = subprocess.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                f"label={BRATA_CLEANUP_LABEL}",
                "--filter",
                "status=created",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    ids = [line.strip() for line in (ps.stdout or "").splitlines() if line.strip()]
    if not ids:
        return
    try:
        subprocess.run(
            ["docker", "rm", "-f", *ids],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return


def _run_docker_sdk(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    client = _docker_client()
    if client is None:
        raise RuntimeError("Docker SDK is unavailable")
    spec = _parse_docker_run(cmd)
    text = bool(kwargs.get("text"))
    timeout = kwargs.get("timeout")
    container = None
    try:
        try:
            container = client.containers.create(
                image=spec["image"],
                command=spec["command"],
                environment=spec["environment"] or None,
                volumes=spec["volumes"] or None,
                labels=spec["labels"],
                network=spec["network"],
                mem_limit=spec["mem_limit"],
                nano_cpus=spec["nano_cpus"],
                detach=True,
            )
        except Exception as exc:
            if exc.__class__.__name__ != "ImageNotFound":
                raise
            client.images.pull(spec["image"])
            container = client.containers.create(
                image=spec["image"],
                command=spec["command"],
                environment=spec["environment"] or None,
                volumes=spec["volumes"] or None,
                labels=spec["labels"],
                network=spec["network"],
                mem_limit=spec["mem_limit"],
                nano_cpus=spec["nano_cpus"],
                detach=True,
            )
        container.start()
        result = container.wait(timeout=timeout)
        exit_code = int(result.get("StatusCode", 1))
        try:
            stdout = container.logs(stdout=True, stderr=False)
            stderr = container.logs(stdout=False, stderr=True)
        except Exception as exc:
            return _completed_error(cmd, exc, text)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=exit_code,
            stdout=_decode_logs(stdout or b"", text),
            stderr=_decode_logs(stderr or b"", text),
        )
    except Exception as exc:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass
        if exc.__class__.__name__ in {"ReadTimeout", "Timeout", "ConnectionError"}:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout) from exc
        return _completed_error(cmd, exc, text)
    finally:
        if container is not None and spec.get("remove", False):
            try:
                container.remove(force=True)
            except Exception:
                pass


def run_docker_with_cleanup(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """Run docker command and remove the created container on interruption.

    ``docker run --rm`` removes containers only after Docker observes a normal
    container lifecycle. If the Python parent is killed while the container is
    still in Docker's Created state, --rm can leave stale containers behind.
    ``--cidfile`` gives us a reliable id to force-remove on timeout or Ctrl-C.
    """
    cleanup_created_brata_containers()
    # For `docker run --rm`, Docker may mark the container for removal as soon
    # as it exits. The SDK backend waits and then fetches logs through a second
    # API call, which can race with removal and return HTTP 409. The CLI path
    # captures stdout/stderr from the attached run process directly.
    has_rm = len(cmd) >= 3 and cmd[0] == "docker" and cmd[1] == "run" and "--rm" in cmd[2:]
    if (
        len(cmd) >= 2
        and cmd[0] == "docker"
        and cmd[1] == "run"
        and not has_rm
        and _docker_client() is not None
    ):
        try:
            return _run_docker_sdk(cmd, **kwargs)
        except ValueError:
            # Unsupported CLI flag; fall back to docker CLI with cidfile cleanup.
            pass
    with tempfile.TemporaryDirectory(prefix="brata_docker_cid_") as td:
        cidfile = Path(td) / "cid"
        run_cmd = _with_cidfile(cmd, cidfile)
        kwargs["env"] = _docker_env(kwargs)
        try:
            return subprocess.run(run_cmd, **kwargs)
        except BaseException:
            try:
                _cleanup_container(cidfile)
                cleanup_created_brata_containers()
            finally:
                raise
