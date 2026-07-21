from .docker_manager import build_docker_image_by_api, build_image
from .discriminator import build_success_check, build_success_check_2, build_success_check_reflection
from .models import BuildExecutionResult, BuildResult, CollectedArtifact, ContainerRunResult, DebugSession
from .runtime import (
    attach_debug_session,
    collect_artifacts,
    commit_container_to_image,
    create_debug_container,
    exec_in_container,
    remove_image,
    stop_and_remove_container,
)
from .workflow import ReproductionWorkflowResult, get_default_artifact_paths, run_reproduction_workflow



def execute_build_pipeline(dockerfile_path, build_system_name, instance=None):
    build_result = build_image(
        dockerfile_path,
        image_tag=getattr(instance, "image_tag", None),
    )
    if not build_result.success:
        message = build_result.error_message or build_result.logs
        return BuildExecutionResult(
            success=False,
            build_result=build_result,
            message=message,
            error_message=message,
            metadata={"failed_stage": "docker_build"},
        )

    build_check_passed, check_message = build_success_check_2(dockerfile_path, build_result.logs, build_system_name)
    if not build_check_passed:
        return BuildExecutionResult(
            success=False,
            build_result=build_result,
            message=check_message,
            error_message=check_message,
            build_check_passed=False,
            reflection_passed=False,
            metadata={"failed_stage": "build_success_check"},
        )

    return BuildExecutionResult(
        success=True,
        build_result=build_result,
        message=check_message,
        build_check_passed=True,
        reflection_passed=True,
        metadata={"failed_stage": None},
    )


def executor(dockerfile_path, build_system_name, instance=None):
    execution_result = execute_build_pipeline(dockerfile_path, build_system_name, instance=instance)
    if instance is None:
        return execution_result.success, execution_result.message
    return execution_result.success, execution_result.message, execution_result.image_tag


__all__ = [
    "BuildExecutionResult",
    "BuildResult",
    "CollectedArtifact",
    "ContainerRunResult",
    "DebugSession",
    "ReproductionWorkflowResult",
    "attach_debug_session",
    "build_docker_image_by_api",
    "build_image",
    "collect_artifacts",
    "commit_container_to_image",
    "create_debug_container",
    "execute_build_pipeline",
    "exec_in_container",
    "executor",
    "get_default_artifact_paths",
    "remove_image",
    "run_reproduction_workflow",
    "stop_and_remove_container",
]
