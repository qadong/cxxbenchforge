import json

from .dockerfile_template import dockerfile_template


def _shell_quote(text: str) -> str:
    return text.replace("'", "'\"'\"'")


def _get_build_script_examples(project_name: str, swebench_instance) -> tuple[str, str, str, str]:
    build_system_name = getattr(swebench_instance, "build_system_name", None)
    base_commit = getattr(swebench_instance, "issue_base_commit", "HEAD")
    test_cmd = getattr(swebench_instance, "test_cmd", "ctest") or "ctest"

    if build_system_name == "Autotools":
        configure_cmd = "./configure"
        build_cmd = "make -j$(nproc)"
    elif build_system_name == "Make" or build_system_name is None:
        configure_cmd = "# No configure step needed for standard Makefiles"
        build_cmd = "make -j$(nproc)"
    else:
        configure_cmd = "cmake [add flags selected from the graph] .."
        build_cmd = "make -j$(nproc)"

    compile_sh = f"""
#!/bin/bash
set -e
cd /home/{project_name}
git checkout -f {base_commit}
git submodule update --init --recursive || true
rm -rf build && mkdir build && cd build
{configure_cmd}
{build_cmd}
""".strip()

    build_run = f"""
#!/bin/bash
set -e
cd /home/{project_name}
git checkout -f {base_commit}
git submodule update --init --recursive || true
rm -rf build && mkdir build && cd build
{configure_cmd}
{build_cmd}
{test_cmd}
""".strip()

    test_run = f"""
#!/bin/bash
set -e
cd /home/{project_name}
git checkout -f {base_commit}
git submodule update --init --recursive || true
git apply /home/test.patch
rm -rf build && mkdir build && cd build
{configure_cmd}
{build_cmd}
{test_cmd}
""".strip()

    fix_run = f"""
#!/bin/bash
set -e
cd /home/{project_name}
git checkout -f {base_commit}
git submodule update --init --recursive || true
git apply /home/fix.patch
git apply /home/test.patch
rm -rf build && mkdir build && cd build
{configure_cmd}
{build_cmd}
{test_cmd}
""".strip()
    return compile_sh, build_run, test_run, fix_run


def get_initial_prompt(project_name, user_intention, environment_requirement, dependency, docs, swebench_instance=None):
    if len(dependency) > 20:
        potential_dependency = {k: dependency[k] for k in list(dependency)[:10]}
    else:
        potential_dependency = dependency

    compile_options = getattr(swebench_instance, "compile_options", {}) or {}
    build_option_hints = getattr(swebench_instance, "build_option_hints", []) or []
    dependency_graph_summary = getattr(swebench_instance, "dependency_graph_summary", []) or []
    compile_options_text = getattr(swebench_instance, "compile_options_text", "") or ""
    compile_options_str = json.dumps(build_option_hints or compile_options, indent=2, ensure_ascii=False)
    dependency_graph_str = json.dumps(dependency_graph_summary, indent=2, ensure_ascii=False)
    issue_description = getattr(swebench_instance, "issue_description", "")
    build_system_name = getattr(swebench_instance, "build_system_name", "Unknown")
    ubuntu_version = getattr(swebench_instance, "ubuntu_version", "22.04")
    issue_base_commit = getattr(swebench_instance, "issue_base_commit", "HEAD")
    test_cmd = getattr(swebench_instance, "test_cmd", "ctest") or "ctest"
    structure_string = getattr(swebench_instance, "structure_string", "")
    documented_dependency_context = getattr(swebench_instance, "documented_dependency_context", "") or ""

    compile_example, build_run_example, test_run_example, fix_run_example = _get_build_script_examples(
        project_name,
        swebench_instance,
    )

    prompt_template = f"""
You are an expert software development engineer specializing in C++ and Docker. Your task is to generate a precise Dockerfile to create a reproducible build and test environment for the project '{project_name}'.

The ultimate goal is to use the project's own existing test suite to replicate a bug and verify its fix.

CRITICAL DIRECTIVES:
1. You MUST create the four shell scripts `compile.sh`, `build_run.sh`, `test_run.sh`, and `fix_run.sh`. This is mandatory.
2. You MUST NOT write any new test programs. Only use the project's existing build/test flow.
3. The Dockerfile MUST copy both `fix.patch` and `test.patch` into `/home/`.
4. The main body of the Dockerfile MUST execute `RUN /home/compile.sh` at the end of the image build. Do not execute `build_run.sh`, `test_run.sh`, or `fix_run.sh` during image build.
5. `test_run.sh` MUST apply `/home/test.patch` and run the repository's full test suite to reproduce the bug.
6. `fix_run.sh` MUST apply both `/home/fix.patch` and `/home/test.patch`, then rerun the same full test suite.
7. `build_run.sh` MUST verify the clean baseline source tree without applying any patches.
8. Group package installation into a small number of stable `RUN apt-get update && apt-get install ... && rm -rf /var/lib/apt/lists/*` layers. Do not split every package into its own RUN line.
9. Do not use `ctest --output-on-failure` unless the issue explicitly requires it.
10. Do not add proxy ARG/ENV/git config lines. Keep the repository on the clean base commit `{issue_base_commit}` before patch application.
11. Test command for this repository: `{test_cmd}`.
12. Do not run `apt-get upgrade` or `apt upgrade`; install only the packages required for this project.
13. Every shell command must be part of a valid Dockerfile instruction such as `RUN`. Never emit bare shell lines like `set -e`, `cd ...`, or `cmake ...` outside a Dockerfile instruction.
14. Do not install `software-properties-common` unless the Dockerfile actually uses `add-apt-repository`.

CONTEXT:
1. Issue Description:
'''
{issue_description}
'''

2. Project Build System and Suggested Ubuntu Version: `{build_system_name}` and `{ubuntu_version}`

3. Relevant Build Option Summary:
```json
{compile_options_str}
```

4. Dependency-Aware COG Summary:
```json
{dependency_graph_str}
```

Use this dependency summary as structured evidence. Prefer high-confidence provider candidates when installing system packages. Prioritize requirements whose `condition_status` is `active_by_default`, and avoid installing providers for `inactive_by_default` alternatives unless the chosen build options explicitly enable that path. Pay attention to versioned requirements such as `Qt6Widgets >= 6.1.0`; do not substitute a different major version unless the build option graph shows that path is active.

5. Raw Build Option Output:
```text
{compile_options_text[:4000]}
```

6. Base Dockerfile Template:
{dockerfile_template}

7. Useful Information:
- User intention / project path context: {user_intention}
- Environment requirement: {environment_requirement}
- Docs: {docs}
- Documented Ubuntu dependency guidance: {documented_dependency_context[:5000]}
- Potential dependencies: {potential_dependency}
- Project structure: {structure_string}

TASK:
Generate the complete Dockerfile.

SCRIPT REQUIREMENTS:
You must generate the following scripts inside the Dockerfile using `RUN printf '...' > /home/<script>.sh` or an equivalent deterministic method, then `RUN chmod +x` them.

1. `/home/compile.sh`
```sh
{compile_example}
```

2. `/home/build_run.sh`
```sh
{build_run_example}
```

3. `/home/test_run.sh`
```sh
{test_run_example}
```

4. `/home/fix_run.sh`
```sh
{fix_run_example}
```

Return only the Dockerfile content inside a single markdown code block.
"""
    return prompt_template


prompt_template_for_modification = """
You are an intelligent software development engineer and Docker expert. Your task is to debug and modify a Dockerfile that failed during the docker build process.

Strict requirements:
1. Keep the four scripts `compile.sh`, `build_run.sh`, `test_run.sh`, and `fix_run.sh` in the Dockerfile.
2. The Dockerfile must still copy `fix.patch` and `test.patch` into `/home/`.
3. The final image build must execute only `RUN /home/compile.sh`.
4. `test_run.sh` must apply `/home/test.patch` and run the project's full test suite.
5. `fix_run.sh` must apply both `/home/fix.patch` and `/home/test.patch`, then rerun the same full test suite.
6. Make minimal changes and keep the beginning of the Dockerfile as stable as possible.
7. Keep the Dockerfile compact: group related package installs into a few stable apt layers instead of one package per RUN.
8. If dependencies, tools, or package versions are missing, install them directly.
9. If a 404 or download failure occurs, correct the link or switch to a more reliable installation strategy.
10. Do not run `apt-get upgrade` or `apt upgrade`; install only required packages.
11. Every shell command must be part of a valid Dockerfile instruction such as `RUN`. Never emit bare shell lines like `set -e`, `cd ...`, or `cmake ...` outside a Dockerfile instruction.
12. Do not install `software-properties-common` unless the Dockerfile actually uses `add-apt-repository`.
13. Return only the complete corrected Dockerfile inside one markdown code block.
"""


prompt_template_for_reproduction_modification = """
You are an expert debugging engineer tasked with fixing a Dockerfile that built successfully but failed reproduction verification.

You must preserve the four-script protocol:
- `compile.sh` builds the clean baseline environment
- `build_run.sh` validates the clean baseline source tree
- `test_run.sh` applies `test.patch` and runs the project's full test suite
- `fix_run.sh` applies both `fix.patch` and `test.patch`, then reruns the same full test suite

Your job is to modify the Dockerfile so that:
1. The clean image still builds by executing only `RUN /home/compile.sh`
2. The generated `test_run.sh` reliably reproduces the issue through the full project test suite
3. The generated `fix_run.sh` reruns the same full test suite after both patches are applied
4. The Dockerfile remains complete and valid

Return only the corrected Dockerfile content inside a single markdown code block.
"""
