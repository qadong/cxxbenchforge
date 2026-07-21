from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from execution_module.runtime import stop_and_remove_container
from execution_module.workflow import ReproductionWorkflowResult, run_reproduction_workflow
from .test_result_parser import LogType, TestCase, TestStatus, analyze_log


class ReproductionVerifier:
    def __init__(self, swebench_instance: Any, image_tag: str | None = None):
        self.swebench_instance = swebench_instance
        self.image_name = image_tag or getattr(swebench_instance, "image_tag", None)
        self.test_cases: Dict[str, TestCase] = {}
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _debug_container_id(workflow_result: ReproductionWorkflowResult) -> str | None:
        return workflow_result.debug_session.container_id if workflow_result.debug_session else None

    @staticmethod
    def _artifacts_payload(workflow_result: ReproductionWorkflowResult) -> List[Dict[str, Any]]:
        return [artifact.__dict__ for artifact in workflow_result.artifacts]

    def _finalize_result(self, result: Dict[str, Any], workflow_result: ReproductionWorkflowResult) -> Dict[str, Any]:
        debug_container_id = self._debug_container_id(workflow_result)
        result.setdefault("artifacts", self._artifacts_payload(workflow_result))
        result.setdefault("debug_container_id", debug_container_id)
        result.setdefault("verification_log_paths", self._write_verification_logs(workflow_result))
        self.swebench_instance.debug_container_id = debug_container_id
        self.swebench_instance.verify_result = result
        return result

    def _artifact_name(self) -> str:
        return str(
            getattr(self.swebench_instance, "instance_id", None)
            or getattr(self.swebench_instance, "artifact_name", None)
            or getattr(self.swebench_instance, "project_name", None)
            or "unknown"
        ).replace("/", "_")

    def _write_verification_logs(self, workflow_result: ReproductionWorkflowResult) -> Dict[str, str]:
        artifact_dir = Path(
            getattr(self.swebench_instance, "artifact_dir", None)
            or Path("dockerfile_playground") / self._artifact_name()
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        steps = {
            "build_run": workflow_result.baseline,
            "test_run": workflow_result.reproduction,
            "fix_run": workflow_result.fix_verification,
        }
        paths: Dict[str, str] = {}
        for name, run_result in steps.items():
            path = artifact_dir / f"verify_{name}.log"
            if run_result is None:
                content = "step did not run\n"
            else:
                content = (
                    f"command: {run_result.command}\n"
                    f"exit_code: {run_result.exit_code}\n"
                    f"success: {run_result.success}\n"
                    f"container_id: {run_result.container_id}\n"
                    "\n"
                    f"{run_result.combined_output}"
                )
            path.write_text(content, encoding="utf-8")
            paths[name] = str(path)
        return paths

    def _update_test_cases_from_map(self, status_map: Dict[str, str], stage: str):
        for test_name, status in status_map.items():
            if test_name not in self.test_cases:
                self.test_cases[test_name] = TestCase(name=test_name)
            if stage == "baseline":
                self.test_cases[test_name].baseline_status = status
            elif stage == "pre_patch":
                self.test_cases[test_name].pre_patch_status = status
            elif stage == "post_patch":
                self.test_cases[test_name].post_patch_status = status

    def _analyze_output(self, output: str, exit_code: int | None, step_name: str) -> Tuple[LogType, Optional[Dict[str, str]]]:
        log_type, parsed_data = analyze_log(output)
        if log_type == LogType.UNKNOWN and exit_code not in (None, 0):
            lowered = output.lower()
            if "error:" in lowered or "fatal error:" in lowered or "make: ***" in lowered:
                log_type = LogType.COMPILATION_ERROR
            elif "no tests" in lowered or "0 tests" in lowered:
                log_type = LogType.NO_TESTS
        self.logger.info(f"{step_name} step log type: {log_type.value}")
        return log_type, parsed_data

    def _analyze_results(self) -> Dict[str, Any]:
        f2p_tests: List[str] = []
        s2p_tests: List[str] = []
        n2p_tests: List[str] = []
        p2p_tests: List[str] = []
        f2s_tests: List[str] = []
        p2f_tests: List[str] = []

        for test_name, case in self.test_cases.items():
            pre_status = case.pre_patch_status
            post_status = case.post_patch_status
            is_post_patch_passing = post_status == TestStatus.PASSED.value
            is_post_patch_skipped = post_status == TestStatus.SKIPPED.value

            if is_post_patch_passing:
                if pre_status == TestStatus.FAILED.value:
                    f2p_tests.append(test_name)
                elif pre_status == TestStatus.SKIPPED.value:
                    s2p_tests.append(test_name)
                elif pre_status is None:
                    n2p_tests.append(test_name)
                elif pre_status == TestStatus.PASSED.value:
                    p2p_tests.append(test_name)
            elif is_post_patch_skipped:
                if pre_status == TestStatus.FAILED.value:
                    f2s_tests.append(test_name)

            if pre_status == TestStatus.PASSED.value:
                if post_status == TestStatus.FAILED.value or post_status is None:
                    p2f_tests.append(test_name)

        final_status = "fail"
        reason = ""
        passing_transitions = f2p_tests + s2p_tests + n2p_tests + f2s_tests
        if not passing_transitions:
            reason = "No tests improved after applying the fix patch."
        elif p2f_tests:
            reason = f"{len(p2f_tests)} regression(s) detected (Pass-to-Fail)."
        else:
            final_status = "success"
            reason = "Verification successful: at least one test improved without regressions."

        test_case_details_list = []
        for case in self.test_cases.values():
            test_case_details_list.append(
                {
                    "name": case.name,
                    "run": case.baseline_status,
                    "test": case.pre_patch_status,
                    "fix": case.post_patch_status,
                }
            )

        return {
            "status": final_status,
            "reason": reason,
            "f2p_count": len(f2p_tests),
            "s2p_count": len(s2p_tests),
            "n2p_count": len(n2p_tests),
            "p2p_count": len(p2p_tests),
            "f2s_count": len(f2s_tests),
            "p2f_count": len(p2f_tests),
            "f2p_tests": f2p_tests,
            "s2p_tests": s2p_tests,
            "n2p_tests": n2p_tests,
            "p2p_tests": p2p_tests,
            "f2s_tests": f2s_tests,
            "p2f_tests": p2f_tests,
            "test_case_details": test_case_details_list,
        }

    def verify_reproduction(self) -> Dict[str, Any]:
        if not self.image_name:
            return {"status": "error", "reason": "No image tag available for reproduction verification."}

        workflow_result = run_reproduction_workflow(
            self.image_name,
            build_system_name=getattr(self.swebench_instance, "build_system_name", None),
            project_name=getattr(self.swebench_instance, "project_name", None),
        )
        result = self._finalize_result(self._workflow_to_verification_result(workflow_result), workflow_result)
        if result.get("status") == "success" and workflow_result.debug_session is not None:
            stop_and_remove_container(workflow_result.debug_session)
            result["debug_container_id"] = None
            self.swebench_instance.debug_container_id = None
        return result

    def _workflow_to_verification_result(self, workflow_result: ReproductionWorkflowResult) -> Dict[str, Any]:
        baseline_output = workflow_result.baseline.combined_output if workflow_result.baseline else ""
        reproduction_output = workflow_result.reproduction.combined_output if workflow_result.reproduction else ""
        fix_output = workflow_result.fix_verification.combined_output if workflow_result.fix_verification else ""

        log_type_baseline, baseline_map = self._analyze_output(
            baseline_output,
            workflow_result.baseline.exit_code if workflow_result.baseline else None,
            "Baseline",
        )
        if log_type_baseline != LogType.TEST_RESULTS or any(
            status == TestStatus.FAILED.value for status in (baseline_map or {}).values()
        ):
            return {
                "status": "error",
                "reason": "Baseline step failed. It must produce test results without failing tests.",
                "log_type": log_type_baseline.value,
                "baseline_output": baseline_output,
            }
        self._update_test_cases_from_map(baseline_map or {}, "baseline")

        log_type_pre, pre_patch_map = self._analyze_output(
            reproduction_output,
            workflow_result.reproduction.exit_code if workflow_result.reproduction else None,
            "Pre-patch",
        )
        if log_type_pre in [LogType.COMPILATION_ERROR, LogType.MEMORY_LEAK]:
            pre_patch_map = {}
        elif log_type_pre == LogType.TEST_RESULTS:
            if not pre_patch_map:
                return {
                    "status": "error",
                    "reason": "Pre-patch run produced test logs, but no test cases were extracted.",
                    "log_type": log_type_pre.value,
                    "reproduction_output": reproduction_output,
                }
            if not any(status in [TestStatus.FAILED.value, TestStatus.SKIPPED.value] for status in pre_patch_map.values()):
                return {
                    "status": "error",
                    "reason": "Pre-patch run executed without any failing or skipped tests; the bug was not reproduced.",
                    "log_type": log_type_pre.value,
                    "reproduction_output": reproduction_output,
                }
        elif log_type_pre in (LogType.NO_TESTS, LogType.UNKNOWN):
            return {
                "status": "error",
                "reason": f"Pre-patch run did not produce a usable test result log (log type: {log_type_pre.value}).",
                "log_type": log_type_pre.value,
                "reproduction_output": reproduction_output,
            }
        self._update_test_cases_from_map(pre_patch_map or {}, "pre_patch")

        log_type_post, post_patch_map = self._analyze_output(
            fix_output,
            workflow_result.fix_verification.exit_code if workflow_result.fix_verification else None,
            "Post-patch",
        )
        if log_type_post != LogType.TEST_RESULTS:
            return {
                "status": "fail",
                "reason": f"Post-patch script failed to produce test results (log type: {log_type_post.value}).",
                "log_type": log_type_post.value,
                "fix_output": fix_output,
            }
        self._update_test_cases_from_map(post_patch_map or {}, "post_patch")

        result = self._analyze_results()
        result.update(
            {
                "baseline_output": baseline_output,
                "reproduction_output": reproduction_output,
                "fix_output": fix_output,
            }
        )
        return result
