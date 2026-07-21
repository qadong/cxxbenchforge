from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import get_env_int
from llm.bot import create_bot
from test_module.test_result_parser import LogType, TestCase, TestStatus, analyze_log

from .models import ContainerRunResult, DebugSession
from .runtime import attach_debug_session, collect_artifacts, exec_in_container
from .workflow import get_default_artifact_paths


PAGER_COMMANDS = (
    "git log",
    "git diff",
    "git show",
    "git blame",
    "journalctl",
)
SETUP_CONVERSATION_WINDOW = 10
MAX_OBSERVATION_CHARS = 20000
MAX_PROMPT_FIELD_CHARS = 12000


DEBUGGER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell_command",
            "description": "Run one non-interactive shell command inside the existing debug container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "A single focused shell command. Do not use exit or sudo.",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_memory",
            "description": "Look up optional historical build/debug experience for a concise error symptom.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A concise build/debug symptom or error message to search for.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_compile_options",
            "description": "Find compile/build options by partial option name or description keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Partial option name or keyword, such as TEST, GTEST, GRPC, PROMETHEUS.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching options to return.",
                        "default": 20,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_test_related_options",
            "description": "Return options likely related to building or running tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching options to return.",
                        "default": 30,
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_compile_option_relations",
            "description": "Return graph neighbors and dependency edges for one compile/build option.",
            "parameters": {
                "type": "object",
                "properties": {
                    "option": {
                        "type": "string",
                        "description": "Exact option name or a unique partial name.",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Traversal depth over option/resource edges.",
                        "default": 1,
                    },
                },
                "required": ["option"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verification",
            "description": "Run build_run.sh, test_run.sh, and fix_run.sh and analyze pass/fail transitions.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_debugging",
            "description": "Request final verification and stop only if the environment is fixed.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]


SYSTEM_PROMPT = """You are an expert C/C++ software developer working inside a Docker container.

MISSION:
Diagnose and fix a broken reproduction environment. You must find a sequence of shell commands that allows the verification scripts to execute correctly:
- /home/build_run.sh: baseline build and full existing test suite on clean source. It must pass.
- /home/test_run.sh: applies only test.patch and should reproduce the issue by failing, crashing, leaking, or producing a failing test.
- /home/fix_run.sh: applies both test.patch and fix.patch. It must pass.

CONTEXT:
- You are already inside an existing Docker container through command execution.
- The project source is under /home/{project_name}.
- The verification scripts are in /home.
- You are root. Do not use sudo.
- You are not responsible for fixing the underlying C/C++ bug.
- You may install dependencies and modify build_run.sh, test_run.sh, and fix_run.sh.
- You must not modify fix.patch, test.patch, or add new test files.
- The scripts must run the full test suite. Do not skip, disable, or remove tests.
- If ctest reports no tests, find the generated test executable and update scripts to run it directly.
- If output is too quiet to parse, adjust test command verbosity without changing test semantics.

TOOL USE:
Use the provided tools instead of inventing shell execution text:
- run_shell_command: run one focused shell command inside the container.
- query_memory: optionally look up prior debug/build experience when you need hints.
- find_compile_options: find CMake/build options by partial name or description keyword.
- find_test_related_options: inspect options likely related to enabling tests.
- get_compile_option_relations: inspect dependencies, packages, targets, and subdirectories related to one option.
- run_verification: run build_run.sh, test_run.sh, and fix_run.sh through the verifier.
- finish_debugging: stop only when you believe verification should pass; final verification will run automatically.

Rules:
- Do not ask the human anything.
- Do not run exit; use finish_debugging.
- For apt installs, use apt-get install -y.
- Avoid interactive pagers. Use git --no-pager where needed.
- Before finish_debugging, run or verify the scripts and make script changes persistent.
"""


USER_PROMPT = """# Issue Description
The following text is the user-reported software issue. It describes the target bug and expected Fail-to-Pass behavior. Do not confuse it with environment verification logs.

```text
{issue_description}
```

# Verification Failure Log
The following JSON is the current reproduction-environment failure from running the generated verification scripts. This is the immediate environment/setup problem you must debug.

```json
{verification_results}
```

# Repair Scope
Your goal is to make the verification scripts work inside this container:
- You may install missing dependencies with apt-get.
- You may edit /home/build_run.sh, /home/test_run.sh, and /home/fix_run.sh.
- You may change build flags, build directories, test commands, and verbosity in those scripts.
- You may inspect repository files, README/build docs, CMake files, and generated build logs.
- You must not modify /home/test.patch or /home/fix.patch.
- You must not skip the full test suite or weaken the intended Fail-to-Pass check.

# Project Structure
```text
{project_structure}
```

# Compile Option Context
The compile/build options graph is available through tools instead of being pasted here. Use:
- find_test_related_options when tests are not built or ctest finds no tests.
- find_compile_options for partial names like TEST, BUILD_TESTING, EXAMPLE, BENCHMARK, SANITIZER.
- get_compile_option_relations to inspect dependencies/conflicts for a specific option.

# Current /home/build_run.sh
```bash
{build_run_sh}
```

# Current /home/test_run.sh
```bash
{test_run_sh}
```

# Current /home/fix_run.sh
```bash
{fix_run_sh}
```

# Current Dockerfile
```Dockerfile
{dockerfile}
```

Memory is available as an optional tool. Use query_memory only when prior experience would help; do not rely on it over current logs and scripts.

Begin with one focused diagnostic or repair tool call. Use run_verification after making meaningful changes.
"""


@dataclass
class DebugAction:
    action: str
    args: Any = None


@dataclass
class DebugObservation:
    content: str
    is_stop: bool = False
    verification: dict[str, Any] | None = None


def _truncate(content: Any, max_length: int = MAX_OBSERVATION_CHARS) -> str:
    if not isinstance(content, str):
        try:
            content = json.dumps(content, indent=2, ensure_ascii=False)
        except TypeError:
            content = str(content)
    if len(content) <= max_length:
        return content
    return content[-max_length:] + "\n\n... (leading content truncated) ..."


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1).strip() if fenced else text
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        object_match = re.search(r"\{.*\}", text, re.DOTALL)
        if not object_match:
            return None
        try:
            parsed = json.loads(object_match.group(0))
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _parse_action(response: str) -> DebugAction | None:
    parsed = _extract_json_object(response)
    action_text = ""
    if parsed:
        action_text = str(parsed.get("action") or parsed.get("Action") or "")
    else:
        action_text = response

    if "<command>" in action_text and "</command>" in action_text:
        command = action_text.split("<command>", 1)[1].split("</command>", 1)[0].strip()
        return DebugAction("command", command)
    if "<memory>" in action_text and "</memory>" in action_text:
        query = action_text.split("<memory>", 1)[1].split("</memory>", 1)[0].strip()
        return DebugAction("memory", query)
    if "<verify>" in action_text:
        return DebugAction("verify")
    if "<stop>" in action_text:
        return DebugAction("stop")
    return None


def _invalid_action_observation() -> str:
    return """Invalid action format. Return exactly one JSON object with 'thought' and 'action'.

Example:
{
  "thought": "The build is failing because OpenSSL headers are missing.",
  "action": "<command>apt-get update && apt-get install -y libssl-dev</command>"
}

Available actions are <command>...</command>, <memory>...</memory>, <verify>, and <stop>."""


def _tokenize_for_memory(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-zA-Z0-9_.:+/-]{3,}", text.lower())}


def _is_unsafe_pager_command(command: str) -> bool:
    lower = command.lower()
    if "--no-pager" in lower or "| cat" in lower or "pager=" in lower:
        return False
    return any(pager_command in lower for pager_command in PAGER_COMMANDS)


class InContainerDebugAgent:
    def __init__(self, swebench_instance: Any, logger: logging.Logger):
        self.swebench_instance = swebench_instance
        self.logger = logger
        self.max_steps = get_env_int("CXXCRAFTER_IN_CONTAINER_DEBUG_MAX_STEPS", 30)
        self.system_prompt = ""
        self.user_prompt = ""

    def run(self, container_id: str, verification_results: dict[str, Any]) -> dict[str, Any]:
        session = attach_debug_session(
            container_id,
            image_tag=getattr(self.swebench_instance, "image_tag", None),
            workdir="/home",
        )
        self.logger.info(
            "Starting src_bak-style in-container ReAct debugger "
            f"for {getattr(self.swebench_instance, 'instance_id', '') or getattr(self.swebench_instance, 'project_name', '')}"
        )

        self.system_prompt = self._system_prompt()
        bot = create_bot(
            self.system_prompt,
            purpose="verification_fix",
            default_provider="deepseek",
            default_model="deepseek-chat",
        )
        commands: list[str] = []
        memory_queries: list[dict[str, Any]] = []
        compile_option_queries: list[dict[str, Any]] = []
        steps: list[dict[str, Any]] = []
        final_verification: dict[str, Any] | None = None

        self.user_prompt = self._initial_user_prompt(session, verification_results)
        response = bot.chat_with_tools(self.user_prompt, tools=DEBUGGER_TOOLS)
        for step_index in range(1, self.max_steps + 1):
            action_results = self._actions_from_response(response)
            observations: list[DebugObservation] = []
            action_records: list[dict[str, Any]] = []
            thought = self._extract_thought(response)

            for action, tool_call_id in action_results:
                observation = self._handle_action(session, action)
                observations.append(observation)
                action_records.append(
                    {
                        "action": action.action if action else None,
                        "args": action.args if action else None,
                        "tool_call_id": tool_call_id,
                        "observation": _truncate(observation.content),
                    }
                )

                if action and action.action == "command" and action.args:
                    commands.append(action.args)
                if action and action.action == "memory":
                    memory_queries.append(
                        {
                            "query": action.args,
                            "observation": _truncate(observation.content, 4000),
                        }
                    )
                if action and action.action.startswith("compile_options."):
                    compile_option_queries.append(
                        {
                            "action": action.action,
                            "args": action.args,
                            "observation": _truncate(observation.content, 4000),
                        }
                    )
                if observation.verification:
                    final_verification = observation.verification
                if tool_call_id:
                    bot.add_tool_result(tool_call_id, _truncate(observation.content))

            combined_observation = "\n\n".join(
                f"[{idx + 1}] {record['action']}:\n{record['observation']}" for idx, record in enumerate(action_records)
            )

            step_record = {
                "step": step_index,
                "thought": thought,
                "actions": action_records,
                "observation": _truncate(combined_observation),
            }
            steps.append(step_record)
            self.logger.info(
                "In-container debugger step %s/%s action=%s",
                step_index,
                self.max_steps,
                ",".join(str(record["action"]) for record in action_records),
            )

            if any(observation.is_stop for observation in observations):
                result = final_verification or {}
                result.setdefault("status", "success")
                result.setdefault("reason", "Final verification successful.")
                result["debug_container_id"] = container_id
                result["commands"] = commands
                result["memory_queries"] = memory_queries
                result["compile_option_queries"] = compile_option_queries
                result["steps"] = steps
                self._write_debug_trajectory(result)
                return result

            if any(record["tool_call_id"] for record in action_records):
                response = bot.chat_with_tools(tools=DEBUGGER_TOOLS)
            else:
                response = bot.chat_with_tools(f"Observation:\n{_truncate(combined_observation)}", tools=DEBUGGER_TOOLS)

        self.logger.info("In-container debugger reached max steps; running final verification.")
        final_verification = self._run_verification(session)
        final_verification["debug_container_id"] = container_id
        final_verification["commands"] = commands
        final_verification["memory_queries"] = memory_queries
        final_verification["compile_option_queries"] = compile_option_queries
        final_verification["steps"] = steps
        if final_verification.get("status") != "success":
            final_verification.setdefault("reason", "Debugger reached max steps without recovering verification.")
        self._write_debug_trajectory(final_verification)
        return final_verification

    def _system_prompt(self) -> str:
        project_name = getattr(self.swebench_instance, "project_name", None) or "project"
        return SYSTEM_PROMPT.format(project_name=project_name)

    def _initial_user_prompt(self, session: DebugSession, verification_results: dict[str, Any]) -> str:
        scripts = {
            "build_run_sh": self._read_file(session, "/home/build_run.sh"),
            "test_run_sh": self._read_file(session, "/home/test_run.sh"),
            "fix_run_sh": self._read_file(session, "/home/fix_run.sh"),
        }
        return USER_PROMPT.format(
            issue_description=_truncate(getattr(self.swebench_instance, "issue_description", ""), MAX_PROMPT_FIELD_CHARS),
            verification_results=_truncate(verification_results, MAX_PROMPT_FIELD_CHARS),
            project_structure=_truncate(
                getattr(self.swebench_instance, "project_structure", "")
                or getattr(self.swebench_instance, "structure_string", ""),
                MAX_PROMPT_FIELD_CHARS,
            ),
            build_run_sh=_truncate(scripts["build_run_sh"], MAX_PROMPT_FIELD_CHARS),
            test_run_sh=_truncate(scripts["test_run_sh"], MAX_PROMPT_FIELD_CHARS),
            fix_run_sh=_truncate(scripts["fix_run_sh"], MAX_PROMPT_FIELD_CHARS),
            dockerfile=_truncate(self._dockerfile_content(session), MAX_PROMPT_FIELD_CHARS),
        )

    def _extract_thought(self, response: str) -> str:
        if not isinstance(response, str):
            return getattr(response, "content", None) or ""
        parsed = _extract_json_object(response)
        if not parsed:
            return ""
        return str(parsed.get("thought") or parsed.get("Thought") or "")

    def _action_from_response(self, response: Any) -> tuple[DebugAction | None, str | None]:
        actions = self._actions_from_response(response)
        return actions[0] if actions else (None, None)

    def _actions_from_response(self, response: Any) -> list[tuple[DebugAction | None, str | None]]:
        tool_calls = getattr(response, "tool_calls", None)
        if tool_calls:
            actions: list[tuple[DebugAction | None, str | None]] = []
            for tool_call in tool_calls:
                actions.append((self._action_from_tool_call(tool_call), tool_call.id))
            return actions

        content = response if isinstance(response, str) else getattr(response, "content", "") or ""
        return [(_parse_action(content), None)]

    def _action_from_tool_call(self, tool_call: Any) -> DebugAction | None:
        function_name = tool_call.function.name
        try:
            args = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        if function_name == "run_shell_command":
            return DebugAction("command", str(args.get("command", "")).strip())
        if function_name == "query_memory":
            return DebugAction("memory", str(args.get("query", "")).strip())
        if function_name == "find_compile_options":
            return DebugAction(
                "compile_options.find",
                {
                    "query": str(args.get("query", "")).strip(),
                    "limit": int(args.get("limit") or 20),
                },
            )
        if function_name == "find_test_related_options":
            return DebugAction(
                "compile_options.test_related",
                {
                    "limit": int(args.get("limit") or 30),
                },
            )
        if function_name == "get_compile_option_relations":
            return DebugAction(
                "compile_options.relations",
                {
                    "option": str(args.get("option", "")).strip(),
                    "depth": int(args.get("depth") or 1),
                },
            )
        if function_name == "run_verification":
            return DebugAction("verify")
        if function_name == "finish_debugging":
            return DebugAction("stop")
        return None

    def _handle_action(self, session: DebugSession, action: DebugAction | None) -> DebugObservation:
        if not action:
            return DebugObservation(_invalid_action_observation())

        if action.action == "command":
            command = action.args or ""
            if not command:
                return DebugObservation(_invalid_action_observation())
            if re.fullmatch(r"\s*exit\s*", command, flags=re.IGNORECASE):
                return DebugObservation("Use <stop> to end the debug session, not <command>exit</command>.")
            if _is_unsafe_pager_command(command):
                return DebugObservation(
                    f"The command `{command}` may hang in an interactive pager. "
                    "Use git --no-pager or pipe to cat, then retry."
                )
            result = exec_in_container(session, command, workdir="/home")
            return DebugObservation(self._command_observation(result))

        if action.action == "memory":
            query = action.args or ""
            if not query:
                return DebugObservation("Memory query was empty. Provide a concise symptom or error message.")
            return DebugObservation(self._query_memory(query))

        if action.action == "compile_options.find":
            query = (action.args or {}).get("query", "")
            limit = (action.args or {}).get("limit", 20)
            return DebugObservation(self._find_compile_options(query, limit=limit))

        if action.action == "compile_options.test_related":
            limit = (action.args or {}).get("limit", 30)
            return DebugObservation(self._find_test_related_options(limit=limit))

        if action.action == "compile_options.relations":
            option = (action.args or {}).get("option", "")
            depth = (action.args or {}).get("depth", 1)
            return DebugObservation(self._get_compile_option_relations(option, depth=depth))

        if action.action == "verify":
            verification = self._run_verification(session)
            return DebugObservation(self._verification_observation(verification), verification=verification)

        if action.action == "stop":
            self.logger.info("Agent requested <stop>; running final automatic verification.")
            verification = self._run_verification(session)
            if verification.get("status") == "success":
                return DebugObservation(
                    "Final verification successful. The environment is fixed.",
                    is_stop=True,
                    verification=verification,
                )
            return DebugObservation(
                "Final verification failed. Continue debugging.\n"
                + self._verification_observation(verification),
                verification=verification,
            )

        return DebugObservation(_invalid_action_observation())

    def _read_file(self, session: DebugSession, path: str) -> str:
        result = exec_in_container(session, f"test -f {path} && cat {path} || true", workdir="/home")
        return result.combined_output if result.success else ""

    def _dockerfile_content(self, session: DebugSession) -> str:
        container_copy = self._read_file(session, "/home/Dockerfile")
        if container_copy.strip():
            return container_copy

        artifact_name = self._artifact_name()
        if not artifact_name:
            return ""
        dockerfile_path = Path(
            getattr(self.swebench_instance, "artifact_dir", None)
            or Path("dockerfile_playground") / str(artifact_name).replace("/", "_")
        ) / "Dockerfile"
        try:
            return dockerfile_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _artifact_name(self) -> str:
        return str(
            getattr(self.swebench_instance, "instance_id", None)
            or getattr(self.swebench_instance, "artifact_name", None)
            or getattr(self.swebench_instance, "project_name", None)
            or ""
        ).replace("/", "_")

    def _debug_artifact_dir(self) -> Path:
        artifact_name = self._artifact_name() or "unknown"
        path = Path(getattr(self.swebench_instance, "artifact_dir", None) or Path("dockerfile_playground") / artifact_name)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_debug_trajectory(self, result: dict[str, Any]) -> None:
        artifact_dir = self._debug_artifact_dir()
        system_prompt_path = artifact_dir / "debug_system_prompt.txt"
        user_prompt_path = artifact_dir / "debug_user_prompt.txt"
        tools_path = artifact_dir / "debug_tools.json"
        system_prompt_path.write_text(self.system_prompt or "", encoding="utf-8")
        user_prompt_path.write_text(self.user_prompt or "", encoding="utf-8")
        tools_path.write_text(json.dumps(DEBUGGER_TOOLS, indent=2, ensure_ascii=False), encoding="utf-8")
        trajectory = {
            "instance_id": getattr(self.swebench_instance, "instance_id", None),
            "project_name": getattr(self.swebench_instance, "project_name", None),
            "artifact_name": self._artifact_name(),
            "status": result.get("status"),
            "reason": result.get("reason"),
            "debug_container_id": result.get("debug_container_id"),
            "system_prompt_path": str(system_prompt_path),
            "user_prompt_path": str(user_prompt_path),
            "tools_path": str(tools_path),
            "commands": result.get("commands") or [],
            "memory_queries": result.get("memory_queries") or [],
            "compile_option_queries": result.get("compile_option_queries") or [],
            "steps": result.get("steps") or [],
            "verification": {
                key: value
                for key, value in result.items()
                if key
                not in {
                    "commands",
                    "memory_queries",
                    "compile_option_queries",
                    "steps",
                    "baseline_output",
                    "reproduction_output",
                    "fix_output",
                }
            },
        }
        json_path = artifact_dir / "debug_trajectory.json"
        md_path = artifact_dir / "debug_trajectory.md"
        json_path.write_text(json.dumps(trajectory, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(self._render_debug_trajectory_markdown(trajectory), encoding="utf-8")
        result["debug_trajectory_path"] = str(json_path)
        result["debug_trajectory_markdown_path"] = str(md_path)
        result["debug_system_prompt_path"] = str(system_prompt_path)
        result["debug_user_prompt_path"] = str(user_prompt_path)
        result["debug_tools_path"] = str(tools_path)

    def _render_debug_trajectory_markdown(self, trajectory: dict[str, Any]) -> str:
        lines = [
            f"# Debug Trajectory: {trajectory.get('artifact_name')}",
            "",
            f"- status: `{trajectory.get('status')}`",
            f"- reason: {trajectory.get('reason') or ''}",
            f"- system prompt: `{trajectory.get('system_prompt_path')}`",
            f"- user prompt: `{trajectory.get('user_prompt_path')}`",
            f"- tools: `{trajectory.get('tools_path')}`",
            f"- commands: `{len(trajectory.get('commands') or [])}`",
            f"- memory queries: `{len(trajectory.get('memory_queries') or [])}`",
            f"- compile option queries: `{len(trajectory.get('compile_option_queries') or [])}`",
            f"- steps: `{len(trajectory.get('steps') or [])}`",
            "",
        ]
        for step in trajectory.get("steps") or []:
            lines.extend([f"## Step {step.get('step')}", ""])
            thought = step.get("thought") or ""
            if thought:
                lines.extend(["Thought:", "", "```text", _truncate(thought, 4000), "```", ""])
            for action in step.get("actions") or []:
                lines.extend([f"- action: `{action.get('action')}`", ""])
                args = action.get("args")
                if args:
                    args_text = args if isinstance(args, str) else json.dumps(args, indent=2, ensure_ascii=False)
                    lines.extend(["Args:", "", "```text", _truncate(args_text, 4000), "```", ""])
                observation = action.get("observation") or ""
                if observation:
                    lines.extend(["Observation:", "", "```text", _truncate(observation, 4000), "```", ""])
        return "\n".join(lines)

    def _query_memory(self, query: str) -> str:
        experiences = self._load_experiences()
        if not experiences:
            return (
                "Memory unavailable or empty. Continue by inspecting current scripts, logs, README, "
                "and build artifacts directly."
            )

        query_tokens = _tokenize_for_memory(query)
        if not query_tokens:
            return "Memory query did not contain searchable terms."

        scored: list[tuple[int, dict[str, Any]]] = []
        for experience in experiences:
            searchable = self._experience_search_text(experience)
            tokens = _tokenize_for_memory(searchable)
            score = len(query_tokens & tokens)
            if score:
                scored.append((score, experience))

        if not scored:
            return (
                "No similar memory entry found. Treat current repository files and logs as the source of truth."
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        hints = []
        for score, experience in scored[:3]:
            fingerprint = experience.get("problem_fingerprint", {}) or {}
            solutions = experience.get("solutions", []) or []
            hints.append(
                {
                    "score": score,
                    "type": experience.get("type"),
                    "error_type": fingerprint.get("error_type"),
                    "core_message": (fingerprint.get("details", {}) or {}).get("core_message"),
                    "solutions": [
                        {
                            "summary": solution.get("summary"),
                            "command": solution.get("command"),
                        }
                        for solution in solutions[:5]
                    ],
                }
            )
        return _truncate(
            {
                "memory_policy": (
                    "These are optional historical hints. Verify against current logs/scripts before using them."
                ),
                "query": query,
                "matches": hints,
            },
            12000,
        )

    def _load_experiences(self) -> list[dict[str, Any]]:
        candidate_paths = [
            Path("src/memory_module/experience.json"),
            Path("src_bak/src/memory_module/experience.json"),
        ]
        experiences: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for path in candidate_paths:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    fingerprint = item.get("problem_fingerprint", {}) or {}
                    key = (
                        str(item.get("type", "")),
                        str(fingerprint.get("fingerprint_id", "")),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    experiences.append(item)
        return experiences

    def _experience_search_text(self, experience: dict[str, Any]) -> str:
        fingerprint = experience.get("problem_fingerprint", {}) or {}
        details = fingerprint.get("details", {}) or {}
        solutions = experience.get("solutions", []) or []
        chunks = [
            str(experience.get("type", "")),
            str(fingerprint.get("error_type", "")),
            str(details.get("match", "")),
            str(details.get("core_message", "")),
        ]
        for solution in solutions:
            chunks.append(str(solution.get("summary", "")))
            chunks.append(str(solution.get("command", "")))
        return "\n".join(chunks)

    def _load_compile_options_graph(self) -> dict[str, Any]:
        instance_graph = getattr(self.swebench_instance, "compile_options", None)
        if isinstance(instance_graph, dict) and instance_graph:
            return instance_graph

        artifact_name = self._artifact_name()
        if artifact_name:
            graph_path = Path(
                getattr(self.swebench_instance, "artifact_dir", None)
                or Path("dockerfile_playground") / artifact_name
            ) / "build_options_graph.json"
            try:
                graph = json.loads(graph_path.read_text(encoding="utf-8"))
                if isinstance(graph, dict):
                    return graph
            except (OSError, json.JSONDecodeError):
                pass
        return {}

    def _find_compile_options(self, query: str, *, limit: int = 20) -> str:
        graph = self._load_compile_options_graph()
        options = graph.get("options") or {}
        if not options:
            return "Compile options graph is unavailable or empty."
        needle = str(query or "").strip().lower()
        if not needle:
            return "Compile option query was empty."

        matches = []
        for name, option in options.items():
            searchable = "\n".join(
                [
                    str(name),
                    str(option.get("description", "")),
                    str(option.get("default", "")),
                    str(option.get("defined_in", "")),
                    json.dumps(option.get("metadata", {}), ensure_ascii=False),
                ]
            ).lower()
            if needle in searchable:
                matches.append(self._option_summary(name, option, graph))

        matches.sort(key=lambda item: (0 if needle in item["name"].lower() else 1, item["name"]))
        return _truncate(
            {
                "query": query,
                "match_count": len(matches),
                "matches": matches[: max(1, min(int(limit or 20), 100))],
            },
            12000,
        )

    def _find_test_related_options(self, *, limit: int = 30) -> str:
        graph = self._load_compile_options_graph()
        options = graph.get("options") or {}
        if not options:
            return "Compile options graph is unavailable or empty."
        keywords = (
            "test", "testing", "ctest", "gtest", "googletest", "catch", "doctest",
            "benchmark", "examples", "fuzz", "sanitizer", "asan", "ubsan",
        )
        matches = []
        for name, option in options.items():
            searchable = "\n".join(
                [
                    str(name),
                    str(option.get("description", "")),
                    json.dumps(option.get("metadata", {}), ensure_ascii=False),
                ]
            ).lower()
            score = sum(1 for keyword in keywords if keyword in searchable)
            if score:
                summary = self._option_summary(name, option, graph)
                summary["score"] = score
                matches.append(summary)

        matches.sort(key=lambda item: (-item["score"], item["name"]))
        return _truncate(
            {
                "query": "test-related options",
                "match_count": len(matches),
                "matches": matches[: max(1, min(int(limit or 30), 100))],
            },
            14000,
        )

    def _get_compile_option_relations(self, option_query: str, *, depth: int = 1) -> str:
        graph = self._load_compile_options_graph()
        options = graph.get("options") or {}
        edges = graph.get("edges") or []
        nodes = graph.get("nodes") or {}
        if not options:
            return "Compile options graph is unavailable or empty."
        option_name = self._resolve_option_name(option_query, options)
        if not option_name:
            return _truncate(
                {
                    "error": "No compile option matched query.",
                    "query": option_query,
                    "suggestions": sorted(name for name in options if str(option_query).upper() in name.upper())[:20],
                },
                8000,
            )

        max_depth = max(1, min(int(depth or 1), 3))
        visited: set[str] = set()
        frontier = {f"option:{option_name}"}
        selected_edges = []
        selected_nodes: dict[str, Any] = {}

        for _ in range(max_depth):
            next_frontier: set[str] = set()
            for edge in edges:
                source = edge.get("source")
                target = edge.get("target")
                if source in frontier or target in frontier:
                    selected_edges.append(edge)
                    if source and source not in visited:
                        next_frontier.add(source)
                    if target and target not in visited:
                        next_frontier.add(target)
            visited |= frontier
            frontier = next_frontier - visited
            if not frontier:
                break

        for edge in selected_edges:
            for node_id in (edge.get("source"), edge.get("target")):
                if not node_id:
                    continue
                if node_id.startswith("option:"):
                    name = node_id.split(":", 1)[1]
                    option = options.get(name)
                    if option:
                        selected_nodes[node_id] = self._option_summary(name, option, graph)
                elif node_id in nodes:
                    selected_nodes[node_id] = nodes[node_id]
                else:
                    selected_nodes[node_id] = {"id": node_id}

        option = options.get(option_name, {})
        direct_option_lists = {
            "depends_on": option.get("depends_on", []),
            "negative_depends_on": option.get("negative_depends_on", []),
            "conflicts_with": option.get("conflicts_with", []),
        }
        return _truncate(
            {
                "query": option_query,
                "resolved_option": option_name,
                "option": self._option_summary(option_name, option, graph),
                "direct_option_lists": direct_option_lists,
                "nodes": selected_nodes,
                "edges": selected_edges[:100],
                "edge_count": len(selected_edges),
            },
            18000,
        )

    def _resolve_option_name(self, query: str, options: dict[str, Any]) -> str | None:
        if not query:
            return None
        if query in options:
            return query
        upper_query = query.upper()
        exact_upper = [name for name in options if name.upper() == upper_query]
        if exact_upper:
            return exact_upper[0]
        partial = [name for name in options if upper_query in name.upper()]
        if len(partial) == 1:
            return partial[0]
        return None

    def _option_summary(self, name: str, option: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
        option_node = f"option:{name}"
        incident_edges = [
            edge
            for edge in graph.get("edges", [])
            if edge.get("source") == option_node or edge.get("target") == option_node
        ]
        return {
            "name": name,
            "kind": option.get("kind"),
            "default": option.get("default"),
            "description": option.get("description"),
            "depends_on": option.get("depends_on", []),
            "negative_depends_on": option.get("negative_depends_on", []),
            "conflicts_with": option.get("conflicts_with", []),
            "defined_in": option.get("defined_in"),
            "source": option.get("source"),
            "confidence": option.get("confidence"),
            "related_edge_count": len(incident_edges),
            "related_edges": incident_edges[:8],
        }

    def _command_observation(self, result: ContainerRunResult) -> str:
        return _truncate(
            {
                "command": result.command,
                "exit_code": result.exit_code,
                "success": result.success,
                "output": result.combined_output,
            }
        )

    def _write_verification_script_log(self, script_name: str, result: ContainerRunResult) -> str:
        artifact_dir = self._debug_artifact_dir()
        log_name = script_name.removesuffix(".sh")
        path = artifact_dir / f"verify_{log_name}.log"
        content = (
            f"command: {result.command}\n"
            f"exit_code: {result.exit_code}\n"
            f"success: {result.success}\n"
            f"container_id: {result.container_id}\n"
            "\n"
            f"{result.combined_output}"
        )
        path.write_text(content, encoding="utf-8")
        return str(path)

    def _run_verification(self, session: DebugSession) -> dict[str, Any]:
        test_cases: dict[str, TestCase] = {}
        verification_log_paths: dict[str, str] = {}

        def run_and_update(script_name: str, stage: str) -> tuple[ContainerRunResult, LogType, dict[str, str]]:
            command = f"bash /home/{script_name}"
            self.logger.info("In-container verifier running %s", command)
            result = exec_in_container(session, command, workdir="/home")
            verification_log_paths[script_name.removesuffix(".sh")] = self._write_verification_script_log(script_name, result)
            log_type, parsed = analyze_log(result.combined_output)
            parsed = parsed or {}
            for test_name, status in parsed.items():
                if test_name not in test_cases:
                    test_cases[test_name] = TestCase(name=test_name)
                setattr(test_cases[test_name], f"{stage}_status", status)
            return result, log_type, parsed

        baseline, baseline_type, baseline_map = run_and_update("build_run.sh", "baseline")
        if baseline_type != LogType.TEST_RESULTS or not baseline_map or any(
            status != TestStatus.PASSED.value for status in baseline_map.values()
        ):
            return {
                "status": "fail",
                "reason": (
                    "Baseline build_run.sh must produce parseable test results and all baseline tests must pass. "
                    f"Got log type {baseline_type.value}."
                ),
                "verification": {
                    "baseline_log_type": baseline_type.value,
                    "baseline_exit_code": baseline.exit_code,
                    "baseline_output": baseline.combined_output,
                    "verification_log_paths": verification_log_paths,
                },
            }

        pre_patch, pre_type, pre_map = run_and_update("test_run.sh", "pre_patch")
        if pre_type not in (LogType.COMPILATION_ERROR, LogType.MEMORY_LEAK, LogType.TEST_RESULTS):
            return {
                "status": "fail",
                "reason": f"test_run.sh did not reach a usable reproduction signal. Got log type {pre_type.value}.",
                "verification": {
                    "pre_patch_log_type": pre_type.value,
                    "pre_patch_exit_code": pre_patch.exit_code,
                    "pre_patch_output": pre_patch.combined_output,
                    "verification_log_paths": verification_log_paths,
                },
            }
        if pre_type == LogType.TEST_RESULTS and pre_map and not any(
            status in (TestStatus.FAILED.value, TestStatus.SKIPPED.value) for status in pre_map.values()
        ):
            return {
                "status": "fail",
                "reason": "test_run.sh produced all passing tests, so the issue was not reproduced.",
                "verification": {
                    "pre_patch_log_type": pre_type.value,
                    "pre_patch_exit_code": pre_patch.exit_code,
                    "pre_patch_output": pre_patch.combined_output,
                    "verification_log_paths": verification_log_paths,
                },
            }

        post_patch, post_type, post_map = run_and_update("fix_run.sh", "post_patch")
        if post_type != LogType.TEST_RESULTS or not post_map:
            return {
                "status": "fail",
                "reason": f"fix_run.sh must produce parseable passing test results. Got log type {post_type.value}.",
                "verification": {
                    "post_patch_log_type": post_type.value,
                    "post_patch_exit_code": post_patch.exit_code,
                    "post_patch_output": post_patch.combined_output,
                    "verification_log_paths": verification_log_paths,
                },
            }

        f2p: list[str] = []
        s2p: list[str] = []
        n2p: list[str] = []
        p2f: list[str] = []
        details: list[dict[str, str | None]] = []

        for case in test_cases.values():
            if case.post_patch_status == TestStatus.PASSED.value:
                if case.pre_patch_status == TestStatus.FAILED.value:
                    f2p.append(case.name)
                elif case.pre_patch_status == TestStatus.SKIPPED.value:
                    s2p.append(case.name)
                elif case.pre_patch_status is None:
                    n2p.append(case.name)
            if case.pre_patch_status == TestStatus.PASSED.value and case.post_patch_status == TestStatus.FAILED.value:
                p2f.append(case.name)
            details.append(
                {
                    "name": case.name,
                    "run": case.baseline_status,
                    "test": case.pre_patch_status,
                    "fix": case.post_patch_status,
                }
            )

        artifacts = collect_artifacts(
            session,
            get_default_artifact_paths(
                build_system_name=getattr(self.swebench_instance, "build_system_name", None),
                project_name=getattr(self.swebench_instance, "project_name", None),
            ),
        )
        payload = {
            "f2p_tests": f2p,
            "s2p_tests": s2p,
            "n2p_tests": n2p,
            "p2f_tests": p2f,
            "test_case_details": details,
            "baseline_log_type": baseline_type.value,
            "pre_patch_log_type": pre_type.value,
            "post_patch_log_type": post_type.value,
            "baseline_exit_code": baseline.exit_code,
            "pre_patch_exit_code": pre_patch.exit_code,
            "post_patch_exit_code": post_patch.exit_code,
            "baseline_output": baseline.combined_output,
            "reproduction_output": pre_patch.combined_output,
            "fix_output": post_patch.combined_output,
            "verification_log_paths": verification_log_paths,
            "artifacts": [artifact.__dict__ for artifact in artifacts],
        }

        if (f2p or s2p or n2p) and not p2f:
            return {
                "status": "success",
                "reason": "Verification recovered: passing transition found without regressions.",
                **payload,
            }

        return {
            "status": "fail",
            "reason": "No passing transition was found, or regressions were introduced.",
            **payload,
        }

    def _verification_observation(self, verification: dict[str, Any]) -> str:
        compact = {
            "status": verification.get("status"),
            "reason": verification.get("reason"),
            "f2p_tests": verification.get("f2p_tests"),
            "s2p_tests": verification.get("s2p_tests"),
            "n2p_tests": verification.get("n2p_tests"),
            "p2f_tests": verification.get("p2f_tests"),
            "baseline_log_type": verification.get("baseline_log_type")
            or verification.get("verification", {}).get("baseline_log_type"),
            "pre_patch_log_type": verification.get("pre_patch_log_type")
            or verification.get("verification", {}).get("pre_patch_log_type"),
            "post_patch_log_type": verification.get("post_patch_log_type")
            or verification.get("verification", {}).get("post_patch_log_type"),
        }
        return _truncate(compact)
