from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BuildResult:
    success: bool
    image_tag: str | None = None
    image_id: str | None = None
    logs: str = ""
    error_message: str | None = None
    raw_chunks: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BuildExecutionResult:
    success: bool
    build_result: BuildResult
    message: str = ""
    error_message: str | None = None
    build_check_passed: bool = False
    reflection_passed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def image_tag(self) -> str | None:
        return self.build_result.image_tag

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "error_message": self.error_message,
            "build_check_passed": self.build_check_passed,
            "reflection_passed": self.reflection_passed,
            "metadata": self.metadata,
            "build_result": {
                "success": self.build_result.success,
                "image_tag": self.build_result.image_tag,
                "image_id": self.build_result.image_id,
                "logs": self.build_result.logs,
                "error_message": self.build_result.error_message,
                "metadata": self.build_result.metadata,
            },
        }


@dataclass
class ContainerRunResult:
    success: bool
    container_id: str | None = None
    command: str = ""
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    combined_output: str = ""
    error_message: str | None = None
    preserved: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CollectedArtifact:
    path: str
    content: str | None = None
    error_message: str | None = None


@dataclass
class DebugSession:
    image_tag: str
    container_id: str
    workdir: str | None = None
    artifacts: list[CollectedArtifact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
