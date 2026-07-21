import json
import os

from cxxcrafter import CXXCrafter
from execution_module import (
    attach_debug_session,
    collect_artifacts,
    exec_in_container,
    executor,
    get_default_artifact_paths,
    run_reproduction_workflow,
    stop_and_remove_container,
)
from issue_instance.github_issue_instance import IssueInstance


def load_issue_instance(repo_path: str, benchmark_path: str = "benchmark/multi_swebench.jsonl"):
    project_name = os.path.basename(repo_path.rstrip("/"))
    with open(benchmark_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            swe_instance = json.loads(line)
            if swe_instance["repo"].split("/")[-1] == project_name:
                return IssueInstance(swe_instance)
    raise ValueError(f"No benchmark issue instance found for repo '{project_name}' in {benchmark_path}")


def debug_one_project(repo_path: str, issue_instance: IssueInstance | None = None):
    issue_instance = issue_instance or load_issue_instance(repo_path)
    crafter = CXXCrafter(repo_path, issue_instance)
    pipeline_result = crafter.run_pipeline()
    print(pipeline_result.project_name, pipeline_result.final_status)
    print("failure_category:", pipeline_result.failure_category)
    print("result_path:", pipeline_result.output_path)
    for phase in pipeline_result.phases:
        print(f"[{phase.name}] success={phase.success} summary={phase.summary}")
    details = pipeline_result.final_details
    if isinstance(details, dict):
        print("reason:", details.get("reason"))
        if details.get("debug_container_id"):
            print("debug container:", details["debug_container_id"])
    else:
        print(details)
    return pipeline_result


def debug_execution(dockerfile_path: str, build_system_name: str = "CMake"):
    success, message = executor(dockerfile_path, build_system_name=build_system_name)
    print("success:", success)
    print(message)
    return success, message


def debug_reproduction(
    image_tag: str,
    *,
    build_system_name: str | None = None,
    project_name: str | None = None,
):
    result = run_reproduction_workflow(
        image_tag,
        build_system_name=build_system_name,
        project_name=project_name,
    )
    print("success:", result.success)
    print("reason:", result.reason)
    if result.debug_session:
        print("debug container:", result.debug_session.container_id)
    return result


def exec_debug_command(container_id: str, command: str, workdir: str | None = None):
    session = attach_debug_session(container_id, workdir=workdir)
    result = exec_in_container(session, command, workdir=workdir or session.workdir)
    print("exit_code:", result.exit_code)
    if result.stdout:
        print("stdout:")
        print(result.stdout)
    if result.stderr:
        print("stderr:")
        print(result.stderr)
    return result


def show_debug_artifacts(
    container_id: str,
    *,
    build_system_name: str | None = None,
    project_name: str | None = None,
    artifact_paths: list[str] | None = None,
):
    session = attach_debug_session(container_id)
    paths = artifact_paths or get_default_artifact_paths(
        build_system_name=build_system_name,
        project_name=project_name,
    )
    artifacts = collect_artifacts(session, paths)
    for artifact in artifacts:
        print(f"== {artifact.path} ==")
        if artifact.error_message:
            print(f"[error] {artifact.error_message}")
        elif artifact.content:
            print(artifact.content[:4000])
        else:
            print("[empty]")
    return artifacts


def cleanup_debug_container(container_id: str):
    session = attach_debug_session(container_id)
    stop_and_remove_container(session)
    print(f"removed: {container_id}")


if __name__ == "__main__":
    repo_path = "data/top100/DearPyGui"
    debug_one_project(repo_path)
