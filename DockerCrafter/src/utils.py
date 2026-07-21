import json
import os
import re
from shutil import copy

def find_latest_dockerfile(directory):
    files = os.listdir(directory)
    max_number = -1
    latest_file = None

    pattern = re.compile(r'Dockerfile-v(\d+)')

    for file in files:
        match = pattern.match(file)
        if match:
            number = int(match.group(1))
            if number > max_number:
                max_number = number
                latest_file = file

    return latest_file

def find_latest_error_message(directory):
    files = os.listdir(directory)
    max_number = -1
    latest_file = None

    pattern = re.compile(r'error_message-v(\d+)')

    for file in files:
        match = pattern.match(file)
        if match:
            number = int(match.group(1))
            if number > max_number:
                max_number = number
                latest_file = file

    return latest_file, max_number

def save_successful_dockerfile(dockerfile_path, artifact_name, solution_dir):
    target_dir = os.path.join(solution_dir, artifact_name)
    os.makedirs(target_dir, exist_ok=True)
    copy(dockerfile_path, target_dir)


def save_pipeline_result(result, output_dir="pipeline_results"):
    os.makedirs(output_dir, exist_ok=True)
    artifact_name = getattr(result, "artifact_name", None) or getattr(result, "project_name", "unknown_project")
    target_path = os.path.join(output_dir, f"{artifact_name}.json")
    payload = result.to_dict() if hasattr(result, "to_dict") else result
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target_path


def save_success_summary(result, output_file="build_success.jsonl"):
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    record = {
        "instance_id": payload.get("instance_id") or payload.get("artifact_name") or payload.get("project_name"),
        "project_name": payload.get("project_name"),
        "artifact_name": payload.get("artifact_name"),
        "success": payload.get("success"),
        "final_status": payload.get("final_status"),
        "failure_category": payload.get("failure_category"),
        "output_path": payload.get("output_path"),
        "final_details": payload.get("final_details"),
    }

    phases = payload.get("phases") or []
    build_phase = next((phase for phase in phases if phase.get("name") == "build_base_image"), None)
    reproduce_phase = next((phase for phase in phases if phase.get("name") == "reproduce_test_env"), None)
    verify_phase = next((phase for phase in phases if phase.get("name") == "verify_reproduction"), None)

    if build_phase:
        build_details = build_phase.get("details") or {}
        record["image_tag"] = build_details.get("image_tag")
        dockerfile_path = build_details.get("dockerfile_path")
        if dockerfile_path and os.path.exists(dockerfile_path):
            with open(dockerfile_path, "r", encoding="utf-8") as f:
                record["dockerfile"] = f.read()
    if reproduce_phase:
        reproduce_details = reproduce_phase.get("details") or {}
        record["reproduction_image_tag"] = reproduce_details.get("image_tag")
    if verify_phase:
        verify_details = verify_phase.get("details") or {}
        verification = verify_details.get("verification") or {}
        record["verify_reason"] = verification.get("reason")
        record["debug_container_id"] = verify_details.get("debug_container_id")

    existing_records = []
    record_key = record["instance_id"]
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if parsed.get("instance_id") != record_key:
                    existing_records.append(parsed)

    existing_records.append(record)
    with open(output_file, "w", encoding="utf-8") as f:
        for item in existing_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return output_file


def save_build_options_artifacts(
    project_dir,
    graph_payload,
    summary_payload,
    raw_text,
    dependency_graph_payload=None,
):
    os.makedirs(project_dir, exist_ok=True)
    graph_path = os.path.join(project_dir, "build_options_graph.json")
    summary_path = os.path.join(project_dir, "build_options_summary.json")
    text_path = os.path.join(project_dir, "build_options_raw.txt")

    with open(graph_path, "w", encoding="utf-8") as f:
        json.dump(graph_payload, f, indent=2, ensure_ascii=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    with open(text_path, "w", encoding="utf-8") as f:
        f.write(raw_text or "")

    paths = {
        "graph_path": graph_path,
        "summary_path": summary_path,
        "raw_text_path": text_path,
    }
    if dependency_graph_payload is not None:
        dependency_graph_path = os.path.join(project_dir, "dependency_graph.json")
        dependency_summary_path = os.path.join(project_dir, "dependency_graph_summary.json")
        with open(dependency_graph_path, "w", encoding="utf-8") as f:
            json.dump(dependency_graph_payload, f, indent=2, ensure_ascii=False)
        with open(dependency_summary_path, "w", encoding="utf-8") as f:
            json.dump(dependency_graph_payload.get("llm_summary", []), f, indent=2, ensure_ascii=False)
        paths["dependency_graph_path"] = dependency_graph_path
        paths["dependency_summary_path"] = dependency_summary_path

    return paths
