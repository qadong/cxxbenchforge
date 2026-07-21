from __future__ import annotations

from typing import Any, Dict, Optional

from config import format_image_tag


class IssueInstance:
    project_name: str
    repo_url: str
    pull_number: int
    golden_patch: str
    test_patch: str
    issue_base_commit: str
    issue_description: str
    compile_options: Optional[Dict[str, Any]] = None
    compile_options_text: Optional[str] = None
    build_option_hints: Optional[list[Dict[str, Any]]] = None
    structure_string: Optional[str] = None
    build_system_name: Optional[str] = None
    build_entry_file: Optional[str] = None
    verify_result: Dict[str, Any] = dict()
    debug_container_id: Optional[str] = None
    create_at: Optional[str] = None

    def __init__(self, swe_instance: Dict[str, Any]):
        self.instance_id = swe_instance["instance_id"]
        self.project_name = swe_instance["repo"].split("/")[-1]
        self.repo_url = change_repo_name_to_url(swe_instance["repo"])
        self.pull_number = swe_instance["pull_number"]
        self.golden_patch = swe_instance["patch"]
        self.test_patch = swe_instance["test_patch"]
        self.issue_base_commit = swe_instance["base_commit"]
        self.issue_description = swe_instance["problem_statement"]
        self.build_system_name = None
        self.compile_options = None
        self.compile_options_text = None
        self.build_option_hints = None
        self.build_entry_file = None
        self.image_tag = format_image_tag(self.project_name, self.pull_number)
        self.test_cmd = None
        self.verify_result = {}
        self.structure_string = None
        self.ubuntu_version = "22.04"
        self.debug_container_id = None
        self.created_at = swe_instance.get("created_at")

    def to_dict(self) -> Dict[str, Any]:
        return vars(self)

    def dump(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def change_repo_name_to_url(repo_name: str) -> str:
    return f"https://github.com/{repo_name}.git"
