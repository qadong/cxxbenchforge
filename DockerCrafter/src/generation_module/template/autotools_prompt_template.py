# src/generation_module/template/autotools_prompt_template.py

from issue_instance.github_issue_instance import IssueInstance

def get_autotools_prompt(project_name, user_intention, environment_requirement, dependency, docs, swebench_instance: IssueInstance = None):
    """
    Get the initial prompt for Autotools-based projects.
    """
    if len(dependency) > 10:
        potential_dependency = {k: dependency[k] for k in list(dependency)[:10]}
    else:
        potential_dependency = dependency
    documented_dependency_context = getattr(swebench_instance, "documented_dependency_context", "") if swebench_instance else ""

    # NOTE: This template uses a generic Dockerfile base. It can be enhanced
    # by using the get_dockerfile_template utility like in the original prompt.
    dockerfile_template_utils = """
# Base image - a common choice for C++ development
FROM ubuntu:20.04

# Set environment variables to non-interactive
ENV DEBIAN_FRONTEND=noninteractive

# Install essential build tools and dependencies for Autotools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    autoconf \
    automake \
    libtool \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Set up a working directory
WORKDIR /home/project
"""

    prompt_template = f"""
You are an expert software development engineer specializing in C++ and Docker. Your task is to generate a precise Dockerfile to create a reproducible build and test environment for the Autotools-based project '{project_name}'.

The ultimate goal is to use the project's **own existing test suite** to replicate a bug and verify its fix.

**CRITICAL DIRECTIVES:**
1.  **You MUST create the four shell scripts** specified below (`compile.sh`, `build_run.sh`, `test_run.sh`, `fix_run.sh`). This is a mandatory requirement.
2.  **You MUST NOT write any new test programs.** Your only job is to set up the environment so that the project's own tests can be run against the provided patches.
3.  **Proxy Configuration**: Do not add proxy ARG/ENV/git config lines.
4.  **Execution Rule**: The Dockerfile must execute only `/home/compile.sh` during image build. Do not execute the other three scripts during image build.
5.  **Test Suite Rule**: `test_run.sh` must apply `/home/test.patch` and run the project's full test suite. `fix_run.sh` must apply both patches and rerun the same full test suite.
---
**CONTEXT & INFORMATION**

**1. Issue Description:**
'''
{swebench_instance.issue_description}
'''

**2. Base Dockerfile Template:**
(Use this as a starting point for system dependencies and setup)
###
{dockerfile_template_utils}
###

**3. Patches:**
The directory `./` contains `fix.patch` (the solution) and `test.patch` (for bug reproduction). These must be copied to the `/home` directory inside the container.

**4. Useful Information:**
* **Environment requirement:** {environment_requirement}
* **Docs:** {docs}
* **Documented Ubuntu dependency guidance:** {documented_dependency_context[:5000]}
* **Potential Dependencies (skip installation if useless):** {potential_dependency}
* **Project Structure:** {swebench_instance.structure_string}
---
**TASK: GENERATE THE DOCKERFILE**

Now, generate the complete Dockerfile following all requirements below.

**A. Script Content Requirements:**
You must generate the following four scripts inside the Dockerfile using `RUN printf "...\" > /home/script_name.sh`. Each script should be made executable (`RUN chmod +x ...`).

**1. `/home/compile.sh` (Compile Script):**
This script builds the clean baseline environment only. It MUST contain these steps:
```shell
#!/bin/bash
set -e
echo "INFO: Building clean baseline environment..."
git checkout {swebench_instance.issue_base_commit}
if [ ! -f configure ]; then
    autoreconf -i
fi
./configure
make -j$(nproc)
```

**2. `/home/build_run.sh` (Baseline Test Script):**
This script confirms the environment is clean before any changes. It MUST contain these steps:
```shell
#!/bin/bash
set -e
echo "INFO: Setting up baseline environment..."
# 1. Checkout the base commit of the issue
git checkout {swebench_instance.issue_base_commit}
# 2. Generate 'configure' script if it doesn't exist
if [ ! -f configure ]; then
    autoreconf -i
fi
# 3. Configure the project
./configure
# 4. Compile the project
make -j$(nproc)
# 5. Run the project's own test suite (using 'make check' which is standard for Autotools)
make check
```

**3. `/home/test_run.sh` (Bug Reproduction Script):**
This script applies the test patch to show the bug. It MUST contain these steps:
```shell
#!/bin/bash
set -e
echo "INFO: Attempting to reproduce the bug..."
# 1. Checkout the base commit
git checkout {swebench_instance.issue_base_commit}
# 2. Apply the test patch
git apply /home/test.patch
# 3. Generate 'configure' script if it doesn't exist
if [ ! -f configure ]; then
    autoreconf -i
fi
# 4. Configure and build the project
./configure
make -j$(nproc)
# 5. Run the project's full test suite
make check
```

**4. `/home/fix_run.sh` (Fix Verification Script):**
This script applies the fix patch to verify the fix. It MUST contain these steps:
```shell
#!/bin/bash
set -e
echo "INFO: Verifying the fix..."
# 1. Checkout the base commit
git checkout {swebench_instance.issue_base_commit}
# 2. Apply both the fix patch and test patch
git apply /home/fix.patch
git apply /home/test.patch
# 3. Generate 'configure' script if it doesn't exist
if [ ! -f configure ]; then
    autoreconf -i
fi
# 4. Configure and build the project
./configure
make -j$(nproc)
# 5. Rerun the same full test suite (we expect all tests to pass here)
make check
```
"""
    return prompt_template
