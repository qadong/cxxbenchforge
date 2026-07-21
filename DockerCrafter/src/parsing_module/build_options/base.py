from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .schema import BuildOptionGraph


class BuildSystemAdapter(ABC):
    build_system_name = "Unknown"

    def __init__(self, project_dir: str, entry_file: str | None = None):
        self.project_dir = Path(project_dir).resolve()
        self.entry_file = entry_file

    @classmethod
    @abstractmethod
    def supports(cls, build_system_name: str | None) -> bool:
        raise NotImplementedError

    def get_entry_path(self) -> Path | None:
        if not self.entry_file:
            return None
        return self.project_dir / self.entry_file

    @abstractmethod
    def get_options_as_str(self, clean_build: bool = True, verbose: bool = False) -> str:
        raise NotImplementedError

    @abstractmethod
    def build_option_graph(self) -> BuildOptionGraph:
        raise NotImplementedError
