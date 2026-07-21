import os
import re
import json
import subprocess
from typing import List, Optional


valid_ext = ['cpp', 'c', 'h', 'hpp', 'cc', 'cxx', 'hh']


def normalize_brata_image_tag(image_tag: str, *, namespace: str = "dongqa930") -> str:
    """
    Prepend the Docker Hub namespace when *image_tag* is a short name.

    Examples
    --------
    - ``pugixml:561`` → ``dongqa930/pugixml:561``
    - ``dongqa930/pugixml:561`` → unchanged (already has a ``/``)
    - ``ghcr.io/org/img:tag`` → unchanged

    Empty strings are returned as-is.
    """
    t = (image_tag or "").strip()
    if not t:
        return t
    if "/" in t:
        return t
    return f"{namespace}/{t}"


_DEFAULT_IMAGE_REGISTRY = "6pqg5gclf6yaz1ch6g.xuanyuan.run"


def apply_mirror_registry(image_ref: str, *, registry: str | None = None) -> str:
    """
    Prepend pull-through / mirror registry host for ``docker pull`` / ``docker run``.

    - If *registry* is ``None``, uses env ``BRATA_IMAGE_REGISTRY`` when set; otherwise
      ``6pqg5gclf6yaz1ch6g.xuanyuan.run``. Set ``BRATA_IMAGE_REGISTRY`` to empty to disable.
    - Skips when *image_ref* already starts with the same host or looks host-qualified
      (first path segment contains ``.`` or is ``localhost``).

    Examples
    --------
    - ``dongqa930/pugixml:561`` → ``6pqg5gclf6yaz1ch6g.xuanyuan.run/dongqa930/pugixml:561``
    - ``docker.io/library/nginx:alpine`` → unchanged
    """
    img = (image_ref or "").strip()
    if not img:
        return img
    if registry is not None:
        reg = registry.strip().rstrip("/")
    else:
        reg = os.environ.get("BRATA_IMAGE_REGISTRY", _DEFAULT_IMAGE_REGISTRY).strip().rstrip("/")
    if not reg:
        return img
    if img.startswith(reg + "/"):
        return img
    host0 = img.split("/", 1)[0]
    if "." in host0 or host0 == "localhost" or host0.startswith("localhost:"):
        return img
    return f"{reg}/{img}"


def apply_patch_add(source_text: str, add_line: int, new_content: str) -> str:
    """
    Applies a patch by inserting new content after a specific line number in the source text.
    """
    lines = source_text.splitlines(True)
    
    # Line numbers are 1-based, list indices are 0-based.
    # To insert *after* line N, we insert at index N in the list.
    insert_position = add_line

    if not (0 <= insert_position <= len(lines)):
        raise ValueError(f"Patch could not be applied: add_line {add_line} is out of bounds. File has {len(lines)} lines.")

    if not new_content.endswith('\n'):
        new_content += '\n'

    lines.insert(insert_position, new_content)

    return "".join(lines)



def parse_patch_for_add(patch_text: str) -> dict:
    """
    Parses a patch string to extract the filepath, the line number for insertion,
    and the new content to add.

    Args:
        patch_text: A string containing <filepath>, <add_line>, and <newstr> tags.

    Returns:
        A dictionary with "filepath", "add_line" (as an integer), and "new_content".

    Raises:
        ValueError: If the patch_text is malformed or missing required tags.
    """
    # Use regex to find content within each tag. re.DOTALL allows '.' to match newlines.
    filepath_match = re.search(r'<filepath>(.*?)</filepath>', patch_text, re.DOTALL)
    add_line_match = re.search(r'<add_line>(.*?)</add_line>', patch_text, re.DOTALL)
    new_match = re.search(r'<newstr>(.*?)</newstr>', patch_text, re.DOTALL)

    # Check if all required tags were found
    if not all([filepath_match, add_line_match, new_match]):
        raise ValueError("Invalid patch format: <filepath>, <add_line>, or <newstr> tag not found.")

    try:
        # Convert the line number to an integer
        add_line = int(add_line_match.group(1).strip())
    except ValueError:
        raise ValueError("Invalid <add_line> value: must be an integer.")

    return {
        "filepath": filepath_match.group(1).strip(),
        "add_line": add_line,
        "new_content": new_match.group(1)
    }



def patch_file_from_string(patch_text: str, project_root: str = '.') -> str:
    """
    Parses a patch string, reads the target file, inserts the new content,
    and writes the changes back to the file.
    """
    patch_data = parse_patch_for_add(patch_text)
    relative_filepath = patch_data["filepath"]
    target_file = os.path.join(project_root, relative_filepath)

    print(f"Reading file: {target_file}")
    with open(target_file, 'r', encoding='utf-8') as f:
        original_source = f.read()

    print(f"Applying patch: inserting content after line {patch_data['add_line']}")
    updated_code = apply_patch_add(
        original_source, 
        patch_data['add_line'], 
        patch_data['new_content']
    )

    print(f"Writing updated content to {target_file}")
    with open(target_file, 'w', encoding='utf-8') as f:
        f.write(updated_code)
        
    print("Patch applied successfully.")
    return target_file


def group_uncovered_branches(branches: list) -> dict:
    """
    Groups a list of uncovered branch dictionaries by function name.

    Args:
        branches: A list of dictionaries, where each dictionary represents an uncovered branch.

    Returns:
        A dictionary where keys are function names and values are lists of branch dictionaries
        belonging to that function.
    """
    grouped = {}
    for branch in branches:
        func_name = branch.get("function")
        if func_name:
            if func_name not in grouped:
                grouped[func_name] = []
            grouped[func_name].append(branch)
    return grouped





def get_all_source_paths_from_diff_string(diff_str: str) -> list:
    """
    Parses a diff string to find ALL modified file paths.

    Args:
        diff_str: A multi-line string containing the diff content for one or more files.

    Returns:
        A list of all found file paths. Returns an empty list if none are found.
    """
    # 1. Create an empty list to store the paths
    found_paths = []
    
    # 2. Iterate through all lines
    for line in diff_str.splitlines():
        if line.startswith('--- a/'):
            path = line.strip().split(' a/')[1]
            # 3. Add the found path to the list instead of returning
            if path.split('.')[-1] in valid_ext and path not in found_paths:
                found_paths.append(path)
            
    # 4. Return the complete list after the loop finishes
    return found_paths

def get_all_source_paths_from_patch(patch_file: str) -> list:
    """
    Parses a patch file to find ALL modified file paths.

    Args:
        patch_file: The path to the patch/diff file.

    Returns:
        A list of all found file paths. Returns an empty list if none are found.
    """
    found_paths = []
    with open(patch_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('--- a/'):
                path = line.strip().split(' a/')[1]
                if path.split('.')[-1] in valid_ext and path not in found_paths:
                    found_paths.append(path)
    return found_paths


def estimate_text_tokens(text: str) -> int:
    """Cheap token estimate for guarding huge reads (same as adversarial_agent tools)."""
    return max(1, len(text) // 4)


def format_lines_with_line_numbers(
    file_path: str,
    lines: list[str],
    *,
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """
    Format already-split lines with the same layout as :func:`read_file_with_line_numbers`
    (header + ``NNN:`` prefixes). Shared by host reads, adversarial tools, and PBT Docker reads.

    *lines* should be one logical line per element (no trailing newlines required).
    """
    total_lines = len(lines)
    if total_lines == 0:
        header = f"// File: {file_path}\n" + ("-" * 40) + "\n"
        return header + f"// The file '{os.path.basename(file_path)}' is empty."

    start_line = max(1, start_line)
    end_line = total_lines if end_line is None else min(total_lines, end_line)
    if start_line > end_line:
        return (
            f"// File: {file_path}\n----------------------------------------\n"
            f"// Invalid range: start_line={start_line}, end_line={end_line}"
        )

    header = f"// File: {file_path}\n"
    if not (start_line == 1 and end_line == total_lines):
        header += f"// Range: {start_line}-{end_line} of {total_lines}\n"
    header += ("-" * 40) + "\n"

    padding = len(str(total_lines))
    numbered_lines = []
    for i in range(start_line - 1, end_line):
        numbered_lines.append(f"{i + 1:>{padding}}: {lines[i].rstrip()}")
    return header + "\n".join(numbered_lines)


def build_file_outline_from_lines(file_path: str, lines: list[str]) -> str:
    """Compact structural outline (same logic as adversarial ``read_file_outline``)."""
    total_lines = len(lines)
    outline = [
        f"// File outline: {file_path}",
        f"// Total lines: {total_lines}",
        "-" * 40,
    ]
    interesting: list[str] = []
    patterns = (
        "TEST(",
        "TEST_CASE(",
        "SECTION(",
        "void ",
        "static ",
        "template<",
        "class ",
        "struct ",
        "int ",
    )
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        if any(token in stripped for token in patterns):
            interesting.append(f"{idx}: {stripped[:140]}")

    if not interesting:
        interesting = [f"{i}: {lines[i - 1].strip()[:140]}" for i in range(1, min(total_lines, 40) + 1)]

    if len(interesting) > 120:
        interesting = interesting[:120] + ["... (outline truncated)"]
    outline.extend(interesting)
    return "\n".join(outline)


def read_file_with_line_numbers(file_path: str, project_path: str) -> str:
    """
    Reads the content from a file, adds the relative file path at the top,
    and prepends line numbers to each line.

    Args:
        file_path: Path relative to *project_path*.
        project_path: Absolute path to the project root.

    Returns:
        A string containing the file content with the relative path and line numbers.
        Returns an error message if the file is not found or another error occurs.
    """
    host_file_path = os.path.join(project_path, file_path)
    if not os.path.exists(host_file_path):
        return f"Error: File not found at '{host_file_path}'"

    try:
        with open(host_file_path, "r", encoding="utf-8") as file:
            content = file.read()
        lines = content.splitlines()
        return format_lines_with_line_numbers(file_path, lines, start_line=1, end_line=None)
    except UnicodeDecodeError:
        return f"Error: Could not decode the file '{file_path}' with UTF-8 encoding."
    except Exception as e:
        return f"An unexpected error occurred while reading the file: {e}"


def extract_patch_from_response(response: str) -> str:
    """
    Extracts the full patch block from the LLM's response string.
    The block is expected to start with <filepath> and end with </newstr>.

    Args:
        response: The raw string response from the LLM.

    Returns:
        The extracted block string, or an empty string if the pattern is not found.
    """
    match = re.search(r'<filepath>.*?</newstr>', response, re.DOTALL)
    if match:
        return match.group(0).strip()
    return ""

def extract_json_from_response(response: str) -> dict:
    """
    Extracts a JSON object from the LLM's response string.
    It looks for content between the first '{' and the last '}'.

    Args:
        response: The raw string response from the LLM, which may include markdown.

    Returns:
        A dictionary parsed from the JSON string, or an empty dictionary if parsing fails.
    """
    # Clean up markdown formatting
    response = re.sub(r'```json\s*', '', response)
    response = re.sub(r'```', '', response)
    
    try:
        start = response.find('{')
        end = response.rfind('}')
        if start != -1 and end != -1 and start < end:
            json_str = response[start:end+1]
            return json.loads(json_str)
    except json.JSONDecodeError:
        return {}
    return {}


def _run_grep(pattern: str, path: str, include_files: Optional[List[str]] = None) -> Optional[str]:
    """
    Runs a recursive grep command and returns the first matching line.
    Internal helper function.
    """
    command = ['grep', '-r', pattern, path]
    print(command)
    if include_files:
        for inc_file in include_files:
            command.extend(['--include', inc_file])
            
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        print('11111111111')
        print(result.stdout)
        # Return the first line of the output, stripped of whitespace
        return result.stdout.splitlines()[0]
    except (subprocess.CalledProcessError, IndexError):
        # CalledProcessError for non-zero exit (not found), IndexError for empty output
        print(22222222)
        return None

def find_test_source_file(project_path: str, test_case_name: str) -> str:
    """
    Finds the source file for a given CTest test case name within a CMake project.

    Args:
        project_path: The root path of the CMake project directory.
        test_case_name: The full name of the test case to find.

    Returns:
        The absolute path to the source file containing the test case.

    Raises:
        FileNotFoundError: If the test case registration, executable definition,
                           or the final source file cannot be found.
        ValueError: If the script fails to parse necessary information from
                    the CMake files.
    """
    # Step 1: Find the add_test() line containing the test case name.
    add_test_line = _run_grep(
        test_case_name, 
        project_path, 
        include_files=['CMakeLists.txt', '*.cmake']
    )
    if not add_test_line:
        raise FileNotFoundError(f"Could not find any 'add_test()' registration for '{test_case_name}'.")

    add_test_command = add_test_line.split(':', 1)[1]

    # Step 2: Extract the executable name from the add_test() command.
    match = re.search(r'add_test\(\s*\S+\s+([^\s\)]+)', add_test_command)
    if not match:
        raise ValueError("Could not parse the executable name from the add_test command.")
        
    executable_path = match.group(1).replace('"', '') # Remove quotes
    executable_name = os.path.basename(executable_path)
    executable_name = re.sub(r'\$\{.*?\}', '', executable_name).strip('/') # Handle CMake variables

    # Step 3: Find the add_executable() line for that executable.
    add_exec_line = _run_grep(
        f"add_executable\\(\\s*{executable_name}",
        project_path,
        include_files=['CMakeLists.txt']
    )
    if not add_exec_line:
        raise FileNotFoundError(f"Could not find 'add_executable()' definition for '{executable_name}'.")

    add_exec_command = add_exec_line.split(':', 1)[1]
    
    # Step 4: Extract all source files from the add_executable() command.
    match = re.search(r'add_executable\(\s*' + executable_name + r'\s+(.*?)\s*\)', add_exec_command, re.DOTALL)
    if not match:
        raise ValueError("Could not parse source files from the add_executable command.")

    sources_str = match.group(1).replace(')', '').strip()
    source_files = re.split(r'\s+', sources_str)
    source_files = [re.sub(r'\$\{.*?\}', '', s).strip() for s in source_files if s]
    
    # Step 5: Grep for the test case name within the identified source files to find the exact one.
    cmake_file_path = add_exec_line.split(':', 1)[0]
    cmake_dir = os.path.dirname(cmake_file_path)
    absolute_source_paths = [os.path.normpath(os.path.join(cmake_dir, f)) for f in source_files]

    command = ['grep', '-l', test_case_name] + absolute_source_paths
    
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip().splitlines()[0]
    except (subprocess.CalledProcessError, IndexError):
        raise FileNotFoundError(f"Could not find '{test_case_name}' in any of the potential source files: {source_files}")


def extract_f2p_tests(json_data):
    """
    Extracts F2P (Failed to Pass) test case information from JSON data in the specified format.
    
    Parameters:
        json_data (dict): JSON data containing test verification results (in Python dictionary format).
        
    Returns:
        dict: A dictionary containing key information about F2P test cases with the following structure:
            {
                "f2p_count": int,          # Total number of F2P test cases
                "f2p_test_names": list,    # List of F2P test case names
                "f2p_test_details": list   # Detailed status information of F2P test cases (including status changes)
            }
    """
    # Initialize the basic structure of the result
    result = {
        "f2p_count": 0,
        "f2p_test_names": [],
        "f2p_test_details": []
    }
    
    # Retrieve the "verify_result" field from the JSON data (where core verification results are stored)
    verify_result = json_data.get("verify_result", {})
    if not verify_result:
        return result  # Return empty result if no verification results are found
    
    # Extract the count and name list of F2P test cases
    result["f2p_count"] = verify_result.get("f2p_count", 0)
    result["f2p_test_names"] = verify_result.get("f2p_tests", [])
    
    # Filter detailed status information of F2P test cases from "test_case_details"
    all_test_details = verify_result.get("test_case_details", [])
    for test in all_test_details:
        test_name = test.get("name")
        # Only retain test cases whose names are in the F2P list and extract their status information
        if test_name in result["f2p_test_names"]:
            detail = {
                "test_name": test_name,
                "original_status": test.get("test"),  # Test status before fix (usually "failed")
                "fixed_status": test.get("fix"),      # Test status after fix (should be "passed")
                "run_status": test.get("run")         # Test execution status (usually "passed")
            }
            result["f2p_test_details"].append(detail)
    
    return result


def extract_test_name_from_patch(patch_content: str) -> Optional[str]:
    """
    Extracts the test name from a patch file's content, suitable for ctest -R.
    It looks for patterns like TEST(TestSuite, TestCase) or TEST_F(TestSuite, TestCase).
    """
    # Regex to find TEST(suite, name) or TEST_F(suite, name), capturing suite and name
    # It handles potential whitespace and comments around the arguments.
    test_pattern = re.compile(
        r'^\+\s*'  # Starts with a '+' for an added line
        r'TEST(?:_F)?\s*\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)',
        re.MULTILINE
    )
    
    match = test_pattern.search(patch_content)
    
    if match:
        test_suite = match.group(1)
        test_name = match.group(2)
        # ctest -R uses the format "TestSuite.TestCase"
        return f"{test_suite}.{test_name}"
        
    return None

# ==============================================================================
# --- Example of how to use the function ---
# ==============================================================================
if __name__ == '__main__':
    # You would call the function like this from another script.
    # The argparse part is just for demonstrating it as a standalone tool.
    find_test_source_file(
        project_path='/path/to/workspace/geos',
        test_case_name='geos::algorithm::distance::DiscreteHausdorffDistance'
    )
