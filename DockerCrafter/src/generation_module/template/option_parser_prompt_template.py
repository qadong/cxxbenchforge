# src/generation_module/template/option_parser_prompt_template.py

def get_option_parser_prompt(build_system_output, build_script_content):
    """
    Get the prompt for parsing build options into a dependency tree.
    """
    prompt = f"""
You are a C++ build system expert. Your task is to analyze the output of a build system's help command and its corresponding build script to create a JSON dependency tree of the build options.

**Build Script Content (`CMakeLists.txt` or `configure.ac`):**
```
{build_script_content}
```

**Build System Help Output (`cmake -L` or `./configure --help`):**
```
{build_system_output}
```

**Your Task:**
Generate a JSON object representing the dependency tree of the build options. Identify parent-child relationships (e.g., an option defined inside an `if(ANOTHER_OPTION)`) and conflicts.

**JSON Format:**
```json
{{
  "OPTION_NAME": {{
    "description": "...",
    "type": "BOOL" | "STRING" | "PATH",
    "default": "...",
    "depends_on": ["PARENT_OPTION"],
    "conflicts_with": ["CONFLICTING_OPTION"]
  }}
}}
```

Return ONLY the JSON content.
"""
    return prompt
