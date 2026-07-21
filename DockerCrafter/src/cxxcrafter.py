import os
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from log_utils import setup_logging, log_the_dockerfile, log_the_error_message
from generation_module import DockerfileGenerator, DockerfileModifier
from utils import save_build_options_artifacts, save_pipeline_result, save_success_summary, save_successful_dockerfile
from config import format_image_tag, get_base_image_build_max_attempts, get_build_fix_max_rounds, get_verification_fix_max_rounds
from parsing_module import parser
from parsing_module.compile_options_parser import (
    get_build_options,
    get_build_options_as_str,
)
from parsing_module.dependency_graph import build_dependency_graph, enrich_compile_option_graph
from parsing_module.utils.build_system_parser import order_build_system
from execution_module import attach_debug_session, commit_container_to_image, execute_build_pipeline, remove_image, stop_and_remove_container
from execution_module.in_container_debugger import InContainerDebugAgent
from issue_instance.github_issue_instance import IssueInstance
from memory_module.experience_manager import learn_from_pipeline_result
from test_module import ReproductionVerifier
from get_repo_structure.get_repo_structure import get_local_repo_structure
from llm.bot import get_global_token_counts, reset_global_token_counts
from config import get_model_price_per_million


@dataclass
class PhaseResult:
    name: str
    success: bool
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    project_name: str
    success: bool
    artifact_name: str | None = None
    instance_id: str | None = None
    phases: list[PhaseResult] = field(default_factory=list)
    final_status: str = "fail"
    final_details: Any = None
    failure_category: str | None = None
    output_path: str | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    estimated_cost: dict[str, Any] = field(default_factory=dict)
    ablation: dict[str, Any] = field(default_factory=dict)

    def add_phase(self, phase: PhaseResult) -> None:
        self.phases.append(phase)

    def latest_phase(self) -> PhaseResult | None:
        return self.phases[-1] if self.phases else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "artifact_name": self.artifact_name,
            "instance_id": self.instance_id,
            "success": self.success,
            "final_status": self.final_status,
            "final_details": self.final_details,
            "failure_category": self.failure_category,
            "output_path": self.output_path,
            "token_usage": self.token_usage,
            "estimated_cost": self.estimated_cost,
            "ablation": self.ablation,
            "phases": [
                {
                    "name": phase.name,
                    "success": phase.success,
                    "summary": phase.summary,
                    "details": phase.details,
                }
                for phase in self.phases
            ],
        }


class CXXCrafter:
    @staticmethod
    def _artifact_name(issue_instance: IssueInstance, project_path: str) -> str:
        raw_name = getattr(issue_instance, "instance_id", None) or os.path.basename(project_path)
        return str(raw_name).replace("/", "_")

    def __init__(
        self,
        project_path,
        issue_instance: IssueInstance,
        *,
        disable_cog: bool = False,
        disable_in_container_debugger: bool = False,
        experiment_name: str | None = None,
    ):
        self.project_path = project_path
        self.start_time = datetime.now().strftime('%Y%m%d_%H%M')
        self.project_name = os.path.basename(project_path)
        self.artifact_name = self._artifact_name(issue_instance, project_path)
        self.experiment_name = self._safe_experiment_name(experiment_name)
        self.artifact_root = self._artifact_root()
        self.project_docker_path = os.path.join(self.artifact_root, self.artifact_name)
        self.dockerfile_path = os.path.join(self.project_docker_path, 'Dockerfile')
        self.log_file = self._log_file_path()
        self.history_dir = None
        self.flag_version = 1
        self.modifier = DockerfileModifier()
        self.flag_reproduction_verison = 1
        self.solution_dir = self._experiment_path("build_solution_base")
        self.pipeline_output_dir = self._experiment_path("pipeline_results")
        self.success_summary_file = self._experiment_file_path("build_success.jsonl")
        self.build_system_name, self.build_entry_file = order_build_system(project_path)
        self.build_options_text = ""
        self.build_options_graph = {}
        self.dependency_graph = {}
        self.dependency_graph_summary = []
        self.build_option_hints = []
        self.build_options_artifact_paths = {}
        self.disable_cog = disable_cog
        self.disable_in_container_debugger = disable_in_container_debugger
        self.structure_string = get_local_repo_structure(project_path)
        self.environment_requirement = None
        self.entry_file = None
        self.potential_dependency = {}
        self.docs = ""
        # self.issue_description = issue_instance.issue_description
        # self.golden_patch = issue_instance.golden_patch
        # self.test_patch = issue_instance.test_patch
        # self.repo_url = issue_instance.repo_url
        # self.pull_number = issue_instance.pull_number
        # self.issue_base_commit = issue_instance.issue_base_commit 

        self.swebench_instance = issue_instance
        reset_global_token_counts()
        issue_instance.compile_options = self.build_options_graph
        issue_instance.compile_options_text = self.build_options_text
        issue_instance.dependency_graph = self.dependency_graph
        issue_instance.dependency_graph_summary = self.dependency_graph_summary
        issue_instance.build_option_hints = self.build_option_hints
        issue_instance.build_entry_file = self.build_entry_file
        issue_instance.structure_string = self.structure_string
        self.image_tag = self._initial_image_tag(issue_instance)
        issue_instance.image_tag = self.image_tag
        issue_instance.artifact_dir = self.project_docker_path
        issue_instance.artifact_root = self.artifact_root
        self.created_image_tags: set[str] = set()
        self.cleanup_failed_image_on_debug_failure = True
        os.makedirs(self.project_docker_path, exist_ok=True)
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        setup_logging(self.log_file, self.artifact_name)
        self.logger = logging.getLogger(__name__)
        self.logger.disabled = False

    @staticmethod
    def _safe_experiment_name(experiment_name: str | None) -> str | None:
        if not experiment_name:
            return None
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", experiment_name.strip())
        return safe_name.strip("._-") or None

    def _artifact_root(self) -> str:
        if not self.experiment_name:
            return "dockerfile_playground"
        return os.path.join("dockerfile_playground", "ablation", self.experiment_name)

    def _experiment_path(self, base_path: str) -> str:
        if not self.experiment_name:
            return base_path
        return os.path.join(base_path, "ablation", self.experiment_name)

    def _experiment_file_path(self, filename: str) -> str:
        if not self.experiment_name:
            return filename
        stem, ext = os.path.splitext(filename)
        return os.path.join("batch_runs", "ablation", self.experiment_name, f"{stem}{ext}")

    def _log_file_path(self) -> str:
        if not self.experiment_name:
            return f"logs/{self.artifact_name}_{self.start_time}.log"
        return os.path.join("logs", "ablation", self.experiment_name, f"{self.artifact_name}_{self.start_time}.log")

    def _initial_image_tag(self, issue_instance: IssueInstance) -> str | None:
        image_tag = getattr(issue_instance, "image_tag", None)
        if not self.experiment_name:
            return image_tag
        image_name = f"ablation_{self.experiment_name}_{self.artifact_name}"
        return format_image_tag(image_name, getattr(issue_instance, "pull_number", "latest"))

    def _ablation_config(self) -> dict[str, Any]:
        return {
            "disable_cog": self.disable_cog,
            "disable_in_container_debugger": self.disable_in_container_debugger,
            "experiment_name": self.experiment_name,
            "artifact_root": self.artifact_root,
            "pipeline_output_dir": self.pipeline_output_dir,
            "success_summary_file": self.success_summary_file,
        }

    def _clear_build_option_context(self) -> None:
        self.build_options_text = ""
        self.build_options_graph = {}
        self.dependency_graph = {}
        self.dependency_graph_summary = []
        self.build_option_hints = []
        self.build_options_artifact_paths = {}
        self.swebench_instance.compile_options = self.build_options_graph
        self.swebench_instance.compile_options_text = self.build_options_text
        self.swebench_instance.dependency_graph = self.dependency_graph
        self.swebench_instance.dependency_graph_summary = self.dependency_graph_summary
        self.swebench_instance.build_option_hints = self.build_option_hints

    def _refresh_build_option_context(self):
        if self.disable_cog:
            self.logger.info("COG ablation enabled; skipping build option parsing.")
            self._clear_build_option_context()
            return
        self.build_options_text = get_build_options_as_str(
            project_dir=self.project_path,
            build_system_name=self.build_system_name,
            entry_file=self.build_entry_file,
            clean_build=True,
            verbose=False,
        )
        graph = get_build_options(
            self.project_path,
            build_system_name=self.build_system_name,
            entry_file=self.build_entry_file,
        )
        base_graph = graph.to_dict()
        self.dependency_graph = build_dependency_graph(
            self.project_path,
            option_graph=base_graph,
            ubuntu_version=getattr(self.swebench_instance, "ubuntu_version", "22.04"),
        )
        self.dependency_graph_summary = self.dependency_graph.get("llm_summary", [])
        self.build_options_graph = enrich_compile_option_graph(base_graph, self.dependency_graph)
        self.build_option_hints = self._summarize_relevant_build_options(graph)
        self.swebench_instance.compile_options = self.build_options_graph
        self.swebench_instance.compile_options_text = self.build_options_text
        self.swebench_instance.dependency_graph = self.dependency_graph
        self.swebench_instance.dependency_graph_summary = self.dependency_graph_summary
        self.swebench_instance.build_option_hints = self.build_option_hints
        self.swebench_instance.build_entry_file = self.build_entry_file
        self.build_options_artifact_paths = save_build_options_artifacts(
            self.project_docker_path,
            self.build_options_graph,
            self.build_option_hints,
            self.build_options_text,
            self.dependency_graph,
        )

    def _summarize_relevant_build_options(self, graph):
        keywords = [
            "test",
            "build",
            "debug",
            "release",
            "shared",
            "static",
            "example",
            "benchmark",
            "sanitizer",
        ]
        selected_names = []
        for keyword in keywords:
            for name, option in graph.options.items():
                lowered_keyword = keyword.lower()
                evidence = " ".join(option.metadata.get("evidence", []))
                haystack = " ".join(
                    [
                        name.lower(),
                        option.description.lower(),
                        evidence.lower(),
                    ]
                )
                if lowered_keyword in haystack:
                    selected_names.append(name)

        deduped_names = list(dict.fromkeys(selected_names))[:12]
        if not deduped_names:
            return []
        summary = []
        for name in deduped_names:
            option = graph.options.get(name)
            if option is None:
                continue
            summary.append(
                {
                    "name": option.name,
                    "kind": option.kind,
                    "default": option.default,
                    "description": option.description,
                    "depends_on": option.depends_on,
                    "negative_depends_on": option.negative_depends_on,
                    "conflicts_with": option.conflicts_with,
                    "defined_in": option.defined_in,
                    "confidence": option.confidence,
                }
            )
        return summary

    def parse_project(self):
        self.logger.info('Parsing project metadata...')
        (
            self.project_name,
            self.project_path,
            self.environment_requirement,
            self.build_system_name,
            self.entry_file,
            self.potential_dependency,
            self.docs,
        ) = parser(self.project_path)
        self.build_entry_file = self.entry_file
        self.swebench_instance.build_system_name = self.build_system_name
        self.swebench_instance.structure_string = self.structure_string
        self._refresh_build_option_context()
        self.logger.info('Project parsing finished.')

    def generate_dockerfile(self):
        self.logger.info('Generating Dockerfile...')
        generator = DockerfileGenerator(
            self.project_name,
            self.project_path,
            self.environment_requirement,
            self.potential_dependency,
            self.docs,
            self.swebench_instance,
        )
        generator.generate_dockerfile()
        if self.history_dir is None:
            self.history_dir = os.path.join(self.project_docker_path, f'history-{self.start_time}')
            os.makedirs(self.history_dir, exist_ok=True)
        log_the_dockerfile(self.dockerfile_path, self.flag_version, self.history_dir)

    def modify_generated_dockerfile(self, error_message: str):
        self.logger.info('Modifying Dockerfile after build failure...')
        modified = self.modifier.modify_dockerfile(self.dockerfile_path, error_message, self.swebench_instance)
        if modified:
            self.flag_version += 1
            if self.history_dir:
                log_the_dockerfile(self.dockerfile_path, self.flag_version, self.history_dir)
        return modified

    def execute_dockerfile(self):
        self.logger.info('Executing Dockerfile build...')
        return execute_build_pipeline(self.project_docker_path, self.build_system_name, instance=self.swebench_instance)

    def _build_existing_dockerfile(self):
        max_attempts = get_base_image_build_max_attempts()
        attempts: list[dict[str, Any]] = []
        last_execution = None
        for attempt in range(1, max_attempts + 1):
            self.logger.info(f"Base image build attempt {attempt}/{max_attempts}")
            execution_result = self.execute_dockerfile()
            last_execution = execution_result
            failure_context = self._build_failure_context(
                {
                    "execution": execution_result.to_dict(),
                    "error": execution_result.error_message or execution_result.message,
                }
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "success": execution_result.success,
                    "message": execution_result.message,
                    "error_message": execution_result.error_message,
                    "failure_context": failure_context,
                    "failed_stage": execution_result.metadata.get("failed_stage"),
                    "image_tag": execution_result.image_tag,
                }
            )
            if execution_result.success:
                self.logger.info("Base image built successfully.")
                self.image_tag = execution_result.image_tag
                self.swebench_instance.image_tag = execution_result.image_tag
                if execution_result.image_tag:
                    self.created_image_tags.add(execution_result.image_tag)
                return True, {
                    "dockerfile_path": self.dockerfile_path,
                    "image_tag": execution_result.image_tag,
                    "attempts": attempts,
                    "execution": execution_result.to_dict(),
                }

            message = execution_result.error_message or execution_result.message
            self.logger.warning(f"Base image build failed. Error: {message}")
            if self.history_dir:
                log_the_error_message(failure_context, self.flag_version, self.history_dir)

        self.logger.error("Failed to build base image after multiple attempts.")
        return False, {
            "dockerfile_path": self.dockerfile_path,
            "attempts": attempts,
            "execution": last_execution.to_dict() if last_execution else None,
            "error": (last_execution.error_message or last_execution.message) if last_execution else "unknown build failure",
        }

    def build_base_image(self):
        """
        Phase 1: Generate and build the main Dockerfile into a reusable image.
        """
        self.logger.info("PHASE 1: Building base image...")
        self.generate_dockerfile()
        max_fix_rounds = get_build_fix_max_rounds()
        rounds: list[dict[str, Any]] = []

        build_ok, build_result = self._build_existing_dockerfile()
        rounds.append(
            {
                "round": 0,
                "type": "initial_build",
                "build_ok": build_ok,
                "build_result": self._snapshot_build_result(build_result),
            }
        )
        if build_ok:
            build_result["fix_rounds"] = rounds
            return True, build_result

        current_error = self._build_failure_context(build_result)
        for round_index in range(1, max_fix_rounds + 1):
            self.logger.info(f"Build-fix round {round_index}/{max_fix_rounds}")
            modified = self.modify_generated_dockerfile(current_error)
            round_info = {
                "round": round_index,
                "type": "dockerfile_fix",
                "modified": modified,
                "trigger_error": current_error,
            }
            if not modified:
                round_info["status"] = "modifier_failed"
                rounds.append(round_info)
                break

            rebuild_ok, rebuild_result = self._build_existing_dockerfile()
            round_info["build_ok"] = rebuild_ok
            round_info["build_result"] = self._snapshot_build_result(rebuild_result)
            round_info["status"] = "success" if rebuild_ok else "build_failed"
            rounds.append(round_info)
            if rebuild_ok:
                rebuild_result["fix_rounds"] = rounds
                return True, rebuild_result
            current_error = self._build_failure_context(rebuild_result)

        build_result["fix_rounds"] = rounds
        return False, build_result

    def rebuild_base_image(self):
        """
        Rebuild the current Dockerfile without regenerating it from scratch.
        """
        self.logger.info("Rebuilding existing Dockerfile after verification fix...")
        return self._build_existing_dockerfile()

    def parse_build_options(self):
        """
        Phase 2: Parse build options from the project's build system.
        """
        self.logger.info("PHASE 2: Parsing build options...")
        if self.disable_cog:
            self.logger.info("COG ablation enabled; build option graph remains empty.")
            self._clear_build_option_context()
            return {}
        self._refresh_build_option_context()
        if self.build_options_text.lower().startswith("error:"):
            self.logger.warning(f"Compile option extraction reported: {self.build_options_text}")
        self.logger.info("PHASE 2: Build options parsed successfully.")
        return self.build_options_graph

    def reproduce_test_env(self, build_options):
        """
        Phase 3: Confirm the built image is ready for in-container reproduction.
        """
        self.logger.info("PHASE 3: Reproducing test environment...")
        if not self.image_tag:
            self.logger.error("No image tag available for reproduction.")
            return False, None
        self.logger.info(f"Using built image '{self.image_tag}' for in-container reproduction.")
        return True, self.image_tag

    def verify_reproduction_in_env(self):
        """
        Phase 4: Verify the issue reproduction in the final test environment.
        """
        self.logger.info("PHASE 4: Verifying reproduction...")
        # This will use the existing ReproductionVerifier logic.
        verifier = ReproductionVerifier(self.swebench_instance, image_tag=self.image_tag)
        verification_results = verifier.verify_reproduction()
        self.swebench_instance.verify_result = verification_results
        self.logger.info(f"Verification results: {verification_results}")
        return verification_results.get('status') == 'success', verification_results

    def get_debug_container_id(self):
        return getattr(self.swebench_instance, "debug_container_id", None)

    def _debug_image_tag(self) -> str:
        if self.experiment_name:
            return format_image_tag(f"ablation_{self.experiment_name}_{self.artifact_name}", "debug-fixed")
        return format_image_tag(self.artifact_name, "debug-fixed")

    def _commit_debug_container(self, debug_container_id: str) -> dict[str, Any]:
        session = attach_debug_session(
            debug_container_id,
            image_tag=getattr(self.swebench_instance, "image_tag", None) or self.image_tag,
            workdir="/home",
        )
        image_tag = self._debug_image_tag()
        image_id = commit_container_to_image(session, image_tag)
        self.image_tag = image_tag
        self.swebench_instance.image_tag = image_tag
        self.created_image_tags.add(image_tag)
        self.logger.info(f"Committed debug container {debug_container_id[:12]} to image {image_tag}")
        return {
            "committed_image_tag": image_tag,
            "committed_image_id": image_id,
        }

    def _cleanup_debug_container(self, debug_container_id: str | None) -> bool:
        if not debug_container_id:
            return False
        try:
            session = attach_debug_session(
                debug_container_id,
                image_tag=getattr(self.swebench_instance, "image_tag", None) or self.image_tag,
                workdir="/home",
            )
            stop_and_remove_container(session)
            self.swebench_instance.debug_container_id = None
            self.logger.info(f"Removed debug container {debug_container_id[:12]}")
            return True
        except Exception as exc:
            self.logger.warning(f"Failed to remove debug container {debug_container_id}: {exc}")
            return False

    def _cleanup_failed_images(self) -> dict[str, Any]:
        if not self.cleanup_failed_image_on_debug_failure:
            self.logger.info("Skipping failed image cleanup because this run is reusing an existing image.")
            return {"skipped": True, "reason": "reusing_existing_image", "removed": [], "failed": []}

        candidate_tags = set(self.created_image_tags)
        removed: list[str] = []
        failed: list[str] = []
        for image_tag in sorted(candidate_tags):
            if remove_image(image_tag):
                removed.append(image_tag)
                self.logger.info(f"Removed failed image {image_tag}")
            else:
                failed.append(image_tag)
                self.logger.warning(f"Failed to remove failed image {image_tag}")

        if getattr(self.swebench_instance, "image_tag", None) in removed:
            self.swebench_instance.image_tag = None
        if self.image_tag in removed:
            self.image_tag = None
        self.created_image_tags.difference_update(removed)
        return {"skipped": False, "removed": removed, "failed": failed}

    def _cleanup_failed_image(self) -> bool:
        cleanup = self._cleanup_failed_images()
        return bool(cleanup.get("removed"))

    def _phase(self, name: str, success: bool, summary: str, **details: Any) -> PhaseResult:
        return PhaseResult(name=name, success=success, summary=summary, details=details)

    @staticmethod
    def _snapshot_build_result(build_result: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in build_result.items() if key != "fix_rounds"}

    @staticmethod
    def _extract_build_error_excerpts(logs: str, *, context_lines: int = 6, max_chars: int = 6000) -> str:
        if not logs:
            return ""

        error_pattern = re.compile(
            r"("
            r"cmake error|"
            r"fatal error:|"
            r"undefined reference|"
            r"collect2: error|"
            r"ld returned|"
            r"\berror:|"
            r"no such file or directory|"
            r"cannot find|"
            r"package .* is not available|"
            r"unable to locate package|"
            r"failed to fetch|"
            r"could not find|"
            r"not found|"
            r"make(?:\[[0-9]+\])?: \*\*\*"
            r")",
            re.IGNORECASE,
        )

        lines = logs.splitlines()
        ranges: list[tuple[int, int]] = []
        for index, line in enumerate(lines):
            if error_pattern.search(line):
                start = max(0, index - context_lines)
                end = min(len(lines), index + context_lines + 1)
                if ranges and start <= ranges[-1][1]:
                    ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
                else:
                    ranges.append((start, end))

        if not ranges:
            return ""

        excerpts: list[str] = []
        total_chars = 0
        for start, end in ranges:
            block = "\n".join(lines[start:end])
            if excerpts:
                block = "...\n" + block
            remaining = max_chars - total_chars
            if remaining <= 0:
                break
            if len(block) > remaining:
                block = block[:remaining] + "\n...[error excerpts truncated]"
            excerpts.append(block)
            total_chars += len(block)
        return "\n".join(excerpts)

    @staticmethod
    def _build_failure_context(build_result: dict[str, Any]) -> str:
        execution = build_result.get("execution") or {}
        build_execution = execution.get("build_result") or {}
        error_message = build_result.get("error") or execution.get("error_message") or execution.get("message") or ""
        logs = build_execution.get("logs") or ""
        error_excerpts = CXXCrafter._extract_build_error_excerpts(logs)
        logs_tail = logs[-4000:] if logs else ""

        sections = []
        if error_message:
            sections.append(f"Build failed with summary error:\n{error_message}")
        if error_excerpts:
            sections.append(f"Relevant docker build error excerpts:\n{error_excerpts}")
        if logs_tail:
            sections.append(f"Relevant docker build log tail:\n{logs_tail}")
        if not sections:
            return "Build failed, but no detailed logs were captured."
        return "\n\n".join(sections)

    def _classify_failure(self, result: PipelineResult) -> str | None:
        latest_phase = result.latest_phase()
        if latest_phase is None or latest_phase.success:
            return None

        if latest_phase.name == "build_base_image":
            execution = latest_phase.details.get("execution") or {}
            metadata = execution.get("metadata") or {}
            return metadata.get("failed_stage") or "build_failure"
        if latest_phase.name == "reproduce_test_env":
            return "reproduction_setup_failure"
        if latest_phase.name == "verify_reproduction":
            verification = latest_phase.details.get("verification") or {}
            if verification.get("status") == "error":
                return "verification_error"
            return "verification_failed"
        return f"{latest_phase.name}_failed"

    def _finalize_pipeline_result(self, result: PipelineResult) -> PipelineResult:
        failure_category = self._classify_failure(result)
        if not (result.success and result.final_status == "success"):
            cleanup = self._cleanup_failed_images()
            result.add_phase(
                self._phase(
                    "cleanup_failed_images",
                    not cleanup.get("failed"),
                    "Removed images for failed pipeline." if cleanup.get("removed") else "No failed images removed.",
                    **cleanup,
                )
            )
        result.failure_category = failure_category
        result.token_usage = get_global_token_counts()
        input_price, output_price = get_model_price_per_million()
        input_tokens = result.token_usage.get("input_tokens", 0)
        output_tokens = result.token_usage.get("output_tokens", 0)
        result.estimated_cost = {
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
            "input_cost": round(input_tokens / 1_000_000 * input_price, 8),
            "output_cost": round(output_tokens / 1_000_000 * output_price, 8),
            "total_cost": round(
                input_tokens / 1_000_000 * input_price + output_tokens / 1_000_000 * output_price,
                8,
            ),
        }
        if result.success and result.final_status == "success":
            try:
                learned_memory = learn_from_pipeline_result(
                    result,
                    artifact_dir=self.project_docker_path,
                    history_dir=self.history_dir,
                    dockerfile_path=self.dockerfile_path,
                    project_name=self.project_name,
                    build_system_name=self.build_system_name,
                )
                result.add_phase(
                    self._phase(
                        "memory_learning",
                        True,
                        "Memory extraction completed." if learned_memory else "No new memory extracted.",
                        learned_count=len(learned_memory),
                        memory_path="src/memory_module/experience.json",
                        artifact_path=os.path.join(self.project_docker_path, "memory_extracted.json")
                        if learned_memory
                        else None,
                    )
                )
            except Exception as exc:
                self.logger.warning(f"Memory extraction failed: {exc}", exc_info=True)
                result.add_phase(
                    self._phase(
                        "memory_learning",
                        False,
                        "Memory extraction failed.",
                        error=str(exc),
                    )
                )
        result.output_path = save_pipeline_result(result, output_dir=self.pipeline_output_dir)
        if result.success and result.final_status == "success":
            save_success_summary(result, output_file=self.success_summary_file)
        return result

    def _run_verification_debug_rounds(self, initial_details: dict[str, Any]):
        if self.disable_in_container_debugger:
            self.logger.info("In-container debugger ablation enabled; skipping verification recovery.")
            self._cleanup_debug_container(self.get_debug_container_id())
            return False, initial_details, []

        max_rounds = get_verification_fix_max_rounds()
        rounds: list[dict[str, Any]] = []
        current_details = initial_details
        debug_container_id = self.get_debug_container_id()

        if debug_container_id:
            self.logger.info("Running in-container debugger before Dockerfile-level verification fixes...")
            agent = InContainerDebugAgent(self.swebench_instance, self.logger)
            agent_result = agent.run(debug_container_id, initial_details)
            rounds.append(
                {
                    "round": 0,
                    "type": "in_container_debugger",
                    "debug_container_id": debug_container_id,
                    "status": agent_result.get("status"),
                    "result": agent_result,
                }
            )
            if agent_result.get("status") == "success":
                commit_info = self._commit_debug_container(debug_container_id)
                agent_result.update(commit_info)
                rounds[-1]["committed_image_tag"] = commit_info["committed_image_tag"]
                rounds[-1]["committed_image_id"] = commit_info["committed_image_id"]
                self._cleanup_debug_container(debug_container_id)
                return True, agent_result, rounds
            current_details = agent_result

        if max_rounds <= 0:
            self._cleanup_debug_container(debug_container_id)
            return False, current_details, rounds

        for round_index in range(1, max_rounds + 1):
            self.logger.info(f"Verification debug round {round_index}/{max_rounds}")
            modified = self.modifier.modify_for_verification_failure(
                self.dockerfile_path,
                current_details,
                self.swebench_instance,
            )
            round_info = {
                "round": round_index,
                "modified": modified,
            }
            if not modified:
                round_info["status"] = "modifier_failed"
                rounds.append(round_info)
                break

            rebuild_ok, rebuild_result = self.rebuild_base_image()
            round_info["rebuild_ok"] = rebuild_ok
            round_info["rebuild_result"] = rebuild_result
            if not rebuild_ok:
                round_info["status"] = "rebuild_failed"
                rounds.append(round_info)
                current_details = {
                    "status": "error",
                    "reason": "Verification-debug rebuild failed.",
                    "rebuild_result": rebuild_result,
                }
                break

            verified, current_details = self.verify_reproduction_in_env()
            round_info["verified"] = verified
            round_info["verification"] = current_details
            round_info["status"] = "success" if verified else "verification_failed"
            rounds.append(round_info)
            if verified:
                return True, current_details, rounds

        self._cleanup_debug_container(self.get_debug_container_id())
        return False, current_details, rounds

    def run_pipeline(self) -> PipelineResult:
        self.logger.info(f"Starting new workflow for {self.project_name}")
        result = PipelineResult(
            project_name=self.project_name,
            artifact_name=self.artifact_name,
            instance_id=getattr(self.swebench_instance, "instance_id", None),
            success=False,
            final_status="fail",
            ablation=self._ablation_config(),
        )

        self.parse_project()
        result.add_phase(
            self._phase(
                "parse_project",
                True,
                "Project metadata parsed.",
                build_system_name=self.build_system_name,
                entry_file=self.build_entry_file,
                environment_requirement=self.environment_requirement,
                build_options_artifacts=self.build_options_artifact_paths,
                ablation=self._ablation_config(),
            )
        )

        base_image_ok, base_result = self.build_base_image()
        if not base_image_ok:
            self.logger.error("Failed to build base image. Aborting.")
            result.add_phase(
                self._phase(
                    "build_base_image",
                    False,
                    "Base image build failed.",
                    **base_result,
                )
            )
            result.final_status = "fail"
            result.final_details = base_result
            return self._finalize_pipeline_result(result)
        result.add_phase(
            self._phase(
                "build_base_image",
                True,
                "Base image built successfully.",
                **base_result,
            )
        )

        build_options = self.parse_build_options()
        parse_success = self.disable_cog or bool(build_options)
        result.add_phase(
            self._phase(
                "parse_build_options",
                parse_success,
                "COG disabled for ablation."
                if self.disable_cog
                else "Build option graph parsed."
                if parse_success
                else "Build option graph is empty; continuing with limited context.",
                build_system_name=self.build_system_name,
                build_entry_file=self.build_entry_file,
                build_option_hints=self.build_option_hints,
                build_options_artifacts=self.build_options_artifact_paths,
                option_count=len(build_options.get("options", {})) if isinstance(build_options, dict) else 0,
                ablation_disabled=self.disable_cog,
            )
        )
        if not build_options:
            self.logger.warning("Build option graph is empty. Continuing with limited context.")

        test_env_ok, image_tag = self.reproduce_test_env(build_options)
        if not test_env_ok:
            self.logger.error("Failed to reproduce test environment. Aborting.")
            result.add_phase(
                self._phase(
                    "reproduce_test_env",
                    False,
                    "Test environment reproduction failed.",
                    image_tag=image_tag,
                )
            )
            result.final_status = "fail"
            result.final_details = "Test environment reproduction failed."
            return self._finalize_pipeline_result(result)
        result.add_phase(
            self._phase(
                "reproduce_test_env",
                True,
                "Reproduction environment is ready.",
                image_tag=image_tag,
            )
        )

        verified, details = self.verify_reproduction_in_env()
        if verified:
            self.logger.info(f"Successfully verified issue for {self.project_name}")
            save_successful_dockerfile(self.dockerfile_path, self.artifact_name, self.solution_dir)
            result.add_phase(
                self._phase(
                    "verify_reproduction",
                    True,
                    "Reproduction verified successfully.",
                    verification=details,
                    debug_container_id=self.get_debug_container_id(),
                )
            )
            result.success = True
            result.final_status = "success"
            result.final_details = details
            return self._finalize_pipeline_result(result)

        self.logger.error(f"Verification failed for {self.project_name}")
        debug_fixed, debug_details, debug_rounds = self._run_verification_debug_rounds(details)
        if debug_rounds:
            result.add_phase(
                self._phase(
                    "verification_debugger",
                    debug_fixed,
                    "Verification debugger completed." if debug_fixed else "Verification debugger did not recover the task.",
                    rounds=debug_rounds,
                    debug_container_id=self.get_debug_container_id(),
                )
            )
        if debug_fixed:
            self.logger.info(f"Verification debugger recovered {self.project_name}")
            save_successful_dockerfile(self.dockerfile_path, self.artifact_name, self.solution_dir)
            result.success = True
            result.final_status = "success"
            result.final_details = debug_details
            return self._finalize_pipeline_result(result)

        result.add_phase(
            self._phase(
                "verify_reproduction",
                False,
                "Reproduction verification failed.",
                verification=debug_details if debug_rounds else details,
                debug_container_id=self.get_debug_container_id(),
            )
        )
        result.final_status = "fail"
        result.final_details = debug_details if debug_rounds else details
        return self._finalize_pipeline_result(result)

    def run_from_existing_image(self, image_tag: str | None = None) -> PipelineResult:
        """
        Resume after base image build by reusing an existing image tag.
        This skips Dockerfile generation/build and starts at build-option parsing + verification/debug.
        """
        if image_tag:
            self.image_tag = image_tag
            self.swebench_instance.image_tag = image_tag
        self.cleanup_failed_image_on_debug_failure = False

        self.logger.info(f"Starting verification-only workflow for {self.project_name} using image {self.image_tag}")
        result = PipelineResult(
            project_name=self.project_name,
            artifact_name=self.artifact_name,
            instance_id=getattr(self.swebench_instance, "instance_id", None),
            success=False,
            final_status="fail",
            ablation=self._ablation_config(),
        )

        self.parse_project()
        result.add_phase(
            self._phase(
                "parse_project",
                True,
                "Project metadata parsed.",
                build_system_name=self.build_system_name,
                entry_file=self.build_entry_file,
                environment_requirement=self.environment_requirement,
                build_options_artifacts=self.build_options_artifact_paths,
                ablation=self._ablation_config(),
            )
        )
        result.add_phase(
            self._phase(
                "reuse_base_image",
                bool(self.image_tag),
                "Reusing existing base image." if self.image_tag else "No reusable image tag provided.",
                image_tag=self.image_tag,
            )
        )
        if not self.image_tag:
            result.final_status = "fail"
            result.final_details = {"status": "error", "reason": "No image tag provided for verification-only run."}
            return self._finalize_pipeline_result(result)

        build_options = self.parse_build_options()
        result.add_phase(
            self._phase(
                "parse_build_options",
                self.disable_cog or bool(build_options),
                "COG disabled for ablation."
                if self.disable_cog
                else "Build option graph parsed."
                if build_options
                else "Build option graph is empty; continuing with limited context.",
                build_system_name=self.build_system_name,
                build_entry_file=self.build_entry_file,
                build_option_hints=self.build_option_hints,
                build_options_artifacts=self.build_options_artifact_paths,
                option_count=len(build_options.get("options", {})) if isinstance(build_options, dict) else 0,
                ablation_disabled=self.disable_cog,
            )
        )

        test_env_ok, reused_image_tag = self.reproduce_test_env(build_options)
        result.add_phase(
            self._phase(
                "reproduce_test_env",
                test_env_ok,
                "Reproduction environment is ready." if test_env_ok else "Test environment reproduction failed.",
                image_tag=reused_image_tag,
            )
        )
        if not test_env_ok:
            result.final_details = "Test environment reproduction failed."
            return self._finalize_pipeline_result(result)

        verified, details = self.verify_reproduction_in_env()
        if verified:
            result.add_phase(
                self._phase(
                    "verify_reproduction",
                    True,
                    "Reproduction verified successfully.",
                    verification=details,
                    debug_container_id=self.get_debug_container_id(),
                )
            )
            result.success = True
            result.final_status = "success"
            result.final_details = details
            return self._finalize_pipeline_result(result)

        debug_fixed, debug_details, debug_rounds = self._run_verification_debug_rounds(details)
        if debug_rounds:
            result.add_phase(
                self._phase(
                    "verification_debugger",
                    debug_fixed,
                    "Verification debugger completed." if debug_fixed else "Verification debugger did not recover the task.",
                    rounds=debug_rounds,
                    debug_container_id=self.get_debug_container_id(),
                )
            )
        if debug_fixed:
            result.success = True
            result.final_status = "success"
            result.final_details = debug_details
            return self._finalize_pipeline_result(result)

        result.add_phase(
            self._phase(
                "verify_reproduction",
                False,
                "Reproduction verification failed.",
                verification=debug_details if debug_rounds else details,
                debug_container_id=self.get_debug_container_id(),
            )
        )
        result.final_details = debug_details if debug_rounds else details
        return self._finalize_pipeline_result(result)

    def run(self):
        """
        Backward-compatible wrapper around the structured pipeline result.
        """
        result = self.run_pipeline()
        return result.project_name, result.final_status, result.final_details
