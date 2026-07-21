from __future__ import annotations

from dataclasses import dataclass, field

from .models import CollectedArtifact, ContainerRunResult, DebugSession
from .runtime import collect_artifacts, create_debug_container, exec_in_container, stop_and_remove_container


@dataclass
class ReproductionWorkflowResult:
    success: bool
    image_tag: str
    baseline: ContainerRunResult | None = None
    reproduction: ContainerRunResult | None = None
    fix_verification: ContainerRunResult | None = None
    debug_session: DebugSession | None = None
    artifacts: list[CollectedArtifact] = field(default_factory=list)
    reason: str = ""


COMMON_ARTIFACT_PATHS = [
    "/tmp/build.log",
    "/tmp/test.log",
    "/tmp/fix.log",
    "/tmp/cxxcrafter_debug/build.log",
    "/tmp/cxxcrafter_debug/test.log",
    "/tmp/cxxcrafter_debug/fix.log",
    "/home/CMakeCache.txt",
    "/home/config.log",
]

BUILD_SYSTEM_ARTIFACT_PATHS = {
    "CMake": [
        "/home/build/CMakeCache.txt",
        "/home/build/Testing/Temporary/LastTest.log",
    ],
    "Autotools": [
        "/home/config.log",
        "/home/config.status",
    ],
    "Meson": [
        "/home/build/meson-logs/meson-log.txt",
        "/home/build/meson-logs/testlog.txt",
    ],
    "Make": [
        "/home/make.log",
    ],
}


def get_default_artifact_paths(
    *,
    build_system_name: str | None = None,
    project_name: str | None = None,
) -> list[str]:
    artifact_paths = list(COMMON_ARTIFACT_PATHS)
    artifact_paths.extend(BUILD_SYSTEM_ARTIFACT_PATHS.get(build_system_name or "", []))

    if project_name:
        project_root = f"/home/{project_name}"
        artifact_paths.extend(
            [
                f"{project_root}/config.log",
                f"{project_root}/CMakeCache.txt",
                f"{project_root}/build/CMakeCache.txt",
                f"{project_root}/build/Testing/Temporary/LastTest.log",
                f"{project_root}/build/meson-logs/meson-log.txt",
                f"{project_root}/build/meson-logs/testlog.txt",
                f"{project_root}/meson-logs/meson-log.txt",
            ]
        )

    # Preserve order while deduplicating.
    return list(dict.fromkeys(artifact_paths))


def run_reproduction_workflow(
    image_tag: str,
    *,
    workdir: str | None = "/home",
    preserve_container_on_failure: bool = True,
    preserve_container_on_success: bool = True,
    artifact_paths: list[str] | None = None,
    build_system_name: str | None = None,
    project_name: str | None = None,
) -> ReproductionWorkflowResult:
    session = create_debug_container(image_tag=image_tag, workdir=workdir)
    artifact_paths = artifact_paths or get_default_artifact_paths(
        build_system_name=build_system_name,
        project_name=project_name,
    )

    baseline = exec_in_container(session, "bash /home/build_run.sh", workdir=workdir)
    if not baseline.success:
        artifacts = collect_artifacts(session, artifact_paths)
        result = ReproductionWorkflowResult(
            success=False,
            image_tag=image_tag,
            baseline=baseline,
            debug_session=session,
            artifacts=artifacts,
            reason="Baseline script failed.",
        )
        if not preserve_container_on_failure:
            stop_and_remove_container(session)
            result.debug_session = None
        return result

    reproduction = exec_in_container(session, "bash /home/test_run.sh", workdir=workdir)
    fix_verification = exec_in_container(session, "bash /home/fix_run.sh", workdir=workdir)

    success = fix_verification.success
    reason = "" if success else "Fix verification script failed."
    artifacts = collect_artifacts(session, artifact_paths)
    result = ReproductionWorkflowResult(
        success=success,
        image_tag=image_tag,
        baseline=baseline,
        reproduction=reproduction,
        fix_verification=fix_verification,
        debug_session=session if preserve_container_on_failure or preserve_container_on_success or success else None,
        artifacts=artifacts,
        reason=reason,
    )
    if (success and not preserve_container_on_success) or (not success and not preserve_container_on_failure):
        stop_and_remove_container(session)
        result.debug_session = None
    return result
