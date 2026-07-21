from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Callable, Dict, Optional, Pattern, Tuple

logger = logging.getLogger(__name__)


class TestCase:
    def __init__(self, name: str):
        self.name = name
        self.baseline_status: Optional[str] = None
        self.pre_patch_status: Optional[str] = None
        self.post_patch_status: Optional[str] = None


class LogType(Enum):
    TEST_RESULTS = "test_results"
    COMPILATION_ERROR = "compilation_error"
    NO_TESTS = "no_tests"
    MEMORY_LEAK = "memory_leak"
    UNKNOWN = "unknown"


class TestStatus(Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    NONE = "none"


ALL_PATTERNS: Dict[TestStatus, Tuple[Pattern[str], ...]] = {
    TestStatus.PASSED: (
        re.compile(r"Test\s+#\d+:\s+(.+?)\s*\.{2,}.*?Passed"),
        re.compile(r"^\[\s*OK\s*\]\s+([a-zA-Z0-9_\/.:+-]+)"),
        re.compile(r"^(?:\[doctest\]\s+)?PASSED!\s+test case:\s*\"([^\"]+)\""),
        re.compile(r"^PASS\s*:\s*([\w:]+)"),
        re.compile(r"^\s*--- PASS:\s+(\S+)(?:\s+\(.+\))?"),
        re.compile(r"^\s*[✔✓]\s+(.*?)(?::\s*\d+ms)?$"),
        re.compile(r"^test\s+(\S+)\s+\.\.\.\s+ok$"),
    ),
    TestStatus.FAILED: (
        re.compile(r"Test\s+#\d+:\s+(.+?)\s*\.{2,}.*?(?:Failed|Timeout)"),
        re.compile(r"^\[\s*FAILED\s*\]\s+([a-zA-Z0-9_\/.:+-]+)"),
        re.compile(r"^(?:\[doctest\]\s+)?FAILED!\s+test case:\s*\"([^\"]+)\""),
        re.compile(r"^FAIL!\s*:\s*([\w:]+)"),
        re.compile(r'error in "([^"]+)"'),
        re.compile(r"^--- FAIL: (\S+)"),
        re.compile(r"^\s*[✘×𐄂]\s+(.*?)(?::\s*\d+ms)?$"),
        re.compile(r"^test\s+(\S+)\s+\.\.\.\s+FAILED$"),
    ),
    TestStatus.SKIPPED: (
        re.compile(r"Test\s+#\d+:\s+(.+?)\s*\.{2,}.*?Not Run"),
        re.compile(r"^(?:SKIP|XFAIL)\s*:\s*([\w:]+)"),
        re.compile(r"^\[\s+SKIPPED\s+\]\s+(\S+?)(?:\s+\(.+\))?$"),
    ),
}


log_type_patterns: Dict[LogType, Pattern[str]] = {
    LogType.COMPILATION_ERROR: re.compile(
        r"(error:|fatal error:|compilation terminated|make: \*\*\*|linker command failed)",
        re.IGNORECASE,
    ),
    LogType.NO_TESTS: re.compile(
        r"(No tests were found|No tests ran|0 tests ran|No test configuration file found!)",
        re.IGNORECASE,
    ),
    LogType.MEMORY_LEAK: re.compile(
        r"(LeakSanitizer: detected memory leaks|AddressSanitizer:.*leaked)",
        re.IGNORECASE,
    ),
}


def _parse_test_results(log: str) -> Optional[Dict[str, str]]:
    test_status_map: Dict[str, str] = {}
    for line in log.split("\n"):
        matched_line = False
        for status_enum, patterns in ALL_PATTERNS.items():
            for pattern in patterns:
                match = pattern.search(line)
                if match:
                    test_name = match.group(1).strip()
                    if test_name not in test_status_map or test_status_map[test_name] != TestStatus.FAILED.value:
                        test_status_map[test_name] = status_enum.value
                    matched_line = True
                    break
            if matched_line:
                break

    summary_marker = "The following tests FAILED:"
    if summary_marker in log:
        summary_block = log.split(summary_marker, 1)[1]
        summary_pattern = re.compile(r"\d+\s+-\s+([\w\d_.:+/-]+)\s+\(([^)]+)\)")
        for line in summary_block.split("\n"):
            match = summary_pattern.search(line)
            if match:
                test_name, reason = match.groups()
                if reason.lower() == "not run":
                    test_status_map[test_name.strip()] = TestStatus.SKIPPED.value
                else:
                    test_status_map[test_name.strip()] = TestStatus.FAILED.value
    return test_status_map if test_status_map else None


def _parse_no_test_log(log: str) -> Dict[str, str]:
    return {}


parser_map: Dict[LogType, Callable[[str], Optional[Dict[str, str]]]] = {
    LogType.TEST_RESULTS: _parse_test_results,
    LogType.COMPILATION_ERROR: lambda log: None,
    LogType.NO_TESTS: _parse_no_test_log,
    LogType.MEMORY_LEAK: lambda log: None,
}


def analyze_log(log: str) -> Tuple[LogType, Optional[Dict[str, str]]]:
    for log_type, pattern in log_type_patterns.items():
        if pattern.search(log):
            results = parser_map[log_type](log)
            return log_type, results

    results = _parse_test_results(log)
    if results:
        return LogType.TEST_RESULTS, results

    return LogType.UNKNOWN, None
