# src/generation_module/template/reproduce_env_prompt_template.py

def get_reproduce_env_prompt(project_name, base_image_tag, build_options_tree, issue_description, test_patch_content):
    """
    Get the prompt for generating the final test environment Dockerfile.
    """
    prompt = f"""
You are a C++ testing and DevOps expert. Your task is to create a Dockerfile that sets up a precise environment to reproduce a specific issue.

**Base Image:**
You MUST use the following base image, which already contains all necessary build dependencies:
`FROM {base_image_tag}`

**Build Options Dependency Tree:**
Here are the available build options for the project. Use this to select the correct options to enable testing.
```json
{build_options_tree}
```

**Issue Description:**
```
{issue_description}
```

**Test Patch Content:**
This patch is intended to reproduce the bug. Analyze its file paths and content for clues about which tests to run.
```diff
{test_patch_content}
```

**Your Task:**
Generate a new Dockerfile (`Dockerfile.test`) with the following characteristics:
1.  It MUST start with `FROM {base_image_tag}`.
2.  Based on the issue description and the test patch, select the most appropriate build options from the dependency tree to enable the relevant tests (e.g., `ENABLE_TESTING`).
3.  It must create the four scripts `compile.sh`, `build_run.sh`, `test_run.sh`, and `fix_run.sh`.
4.  The scripts should use the selected build options when running `cmake` or `./configure`.
5.  `test_run.sh` MUST apply `/home/test.patch` and execute the project's full test suite to reproduce the bug.
6.  `fix_run.sh` MUST apply both `/home/fix.patch` and `/home/test.patch`, then rerun the same full test suite.
7.  The Dockerfile build stage itself must execute only `/home/compile.sh`.

Return ONLY the Dockerfile content in a markdown block.
"""
    return prompt
