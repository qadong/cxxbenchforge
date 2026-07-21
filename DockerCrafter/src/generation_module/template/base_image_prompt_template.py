# src/generation_module/template/base_image_prompt_template.py

def get_base_image_prompt(project_name, evidence, temporal_anchor):
    """
    Get the prompt for generating the base image Dockerfile.
    """
    # Format the parsed dependencies nicely for the prompt
    parsed_deps_str = "None"
    if 'parsed_dependencies' in evidence:
        deps = evidence['parsed_dependencies']
        parsed_deps_str = "\n".join([f"- {name} (version: {version})" for name, version in deps.items()])

    prompt = f"""
You are an expert C++ software build engineer. Your only task is to create a Dockerfile that can successfully compile the project '{project_name}'.

**Goal:** Install all necessary dependencies and build the project. Do not worry about tests, just make the compilation succeed.

**Heuristic Evidence:**

**1. Parsed Dependencies (High Confidence):**
```
{parsed_deps_str}
```

**2. CI/CD and Documentation Files (Clues from the repository):**
```
{evidence}
```

**Temporal Anchor (Suggested Base Image based on project age):**
{temporal_anchor}

**Instructions:**
1.  Start with the suggested base image from the **Temporal Anchor**.
2.  **Prioritize installing the packages from the `Parsed Dependencies` list.** These are very likely to be correct.
3.  Use the other evidence from CI/CD files to guess any remaining required packages and build tools.
4.  Generate a Dockerfile that clones the project and runs the main build command (e.g., `make`, `cmake --build .`).
5.  Return ONLY the Dockerfile content in a markdown block.
"""
    return prompt
