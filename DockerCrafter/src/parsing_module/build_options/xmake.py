from __future__ import annotations

from .generic import SimpleFileAdapter


class XmakeAdapter(SimpleFileAdapter):
    build_system_name = "Xmake"
    help_command = ["xmake", "f", "--help"]
    option_patterns = (
        (r"option\s*\(\s*\"?(?P<name>[A-Za-z0-9_\-]+)\"?\s*\)", "string"),
        (r"set_default\s*\(\s*(?P<default>[^,\)]+)\s*\)", "string"),
    )
