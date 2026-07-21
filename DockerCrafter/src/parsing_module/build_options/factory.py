from __future__ import annotations

from .autotools import AutotoolsAdapter
from .base import BuildSystemAdapter
from .bazel import BazelAdapter
from .build2 import Build2Adapter
from .cmake import CMakeAdapter
from .make import MakeAdapter
from .meson import MesonAdapter
from .ninja import NinjaAdapter
from .premake5 import Premake5Adapter
from .scons import SConsAdapter
from .xmake import XmakeAdapter

ADAPTERS: tuple[type[BuildSystemAdapter], ...] = (
    CMakeAdapter,
    AutotoolsAdapter,
    MesonAdapter,
    BazelAdapter,
    XmakeAdapter,
    SConsAdapter,
    MakeAdapter,
    NinjaAdapter,
    Premake5Adapter,
    Build2Adapter,
)


def get_build_system_adapter(
    project_dir: str,
    build_system_name: str | None,
    entry_file: str | None = None,
) -> BuildSystemAdapter | None:
    for adapter_cls in ADAPTERS:
        if adapter_cls.supports(build_system_name):
            return adapter_cls(project_dir, entry_file=entry_file)
    return None
