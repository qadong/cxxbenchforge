import ast
import os
import re
from llm.bot import GPTBot
import logging

def extract_json_content(text):
    pattern = r"```json(.*?)```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def _path_priority(path):
    normalized = path.replace("\\", "/").lower()
    depth = normalized.count("/")
    penalty = 0
    for marker in (
        ".conan/",
        "conan/",
        "test/",
        "tests/",
        "doc/",
        "docs/",
        "example/",
        "examples/",
        "sample/",
        "samples/",
        "benchmark/",
        "benchmarks/",
        "fuzz/",
        "fuzzing/",
        "third_party/",
        "vendor/",
    ):
        if marker in normalized:
            penalty += 10
    if normalized.startswith((
        ".conan/",
        "conan/",
        "test/",
        "tests/",
        "doc/",
        "docs/",
        "example/",
        "examples/",
        "benchmark/",
        "benchmarks/",
        "fuzz/",
        "fuzzing/",
    )):
        penalty += 20
    return (penalty, depth, len(normalized), normalized)


def _build_system_priority(build_system_name, path):
    normalized = path.replace("\\", "/").lower()
    root_like = normalized.count("/") == 0
    priority_map = {
        "CMake": 0,
        "Meson": 1,
        "Autotools": 2,
        "Make": 3,
        "Ninja": 4,
        "Bazel": 5,
        "Xmake": 6,
        "Scons": 7,
        "Premake5": 8,
        "Build2": 9,
        "Python": 10,
        "Vcpkg": 11,
        "Shell": 12,
    }
    base_priority = priority_map.get(build_system_name, 99)
    if build_system_name == "CMake" and root_like:
        return -1
    if build_system_name == "Bazel" and root_like and "cmakelists.txt" in normalized:
        return base_priority + 5
    return base_priority


def _candidate_priority(item):
    build_system_name, path = item
    return (
        _build_system_priority(build_system_name, path),
        *_path_priority(path),
    )


def _choose_best_candidate(build_system_dict):
    if not build_system_dict:
        return (None, None)

    ranked = sorted(build_system_dict.items(), key=_candidate_priority)
    return ranked[0]


def _parse_llm_build_system_choice(response):
    extracted = extract_json_content(response)
    candidate_texts = [text for text in (extracted, response) if text]

    for text in candidate_texts:
        stripped = text.strip()
        if not stripped:
            continue

        tuple_match = re.search(r"\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\)", stripped)
        if tuple_match:
            return (tuple_match.group(1), tuple_match.group(2))

        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            parsed = None

        if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
            return (str(parsed[0]), str(parsed[1]))

    return None


def remove_prefix(path, prefix):
    if path.startswith(prefix):
        return path[len(prefix):]
    return path



def llm_help_choose_build_system(build_system_dict, project_name):
    logger = logging.getLogger(__name__)
    system_prompt = f"""
        I am working on the project '{project_name}', which can be built using one of the identified build systems listed below. Each build system includes an associated entry file:
        {build_system_dict}
        Please select the most appropriate build system and its corresponding entry file that is most likely to successfully build the entire project. The output should be formatted as a tuple like ```json ('{{build_system_name}}', '{{entry_file_path}}')```.
        Do not include any additional output.
        """
    bot = GPTBot(system_prompt)
    try:
        response = bot.inference()
    except Exception as exc:
        logger.warning("LLM build system selection failed: %s", exc)
        return _choose_best_candidate(build_system_dict)

    build_system = _parse_llm_build_system_choice(response)
    if build_system:
        return build_system

    logger.warning(
        "Unable to parse LLM build system choice for %s. Falling back to heuristic selection. Raw response: %s",
        project_name,
        response,
    )
    return _choose_best_candidate(build_system_dict)


def extract_build_system(project_dir):
    BUILD_FILES = {
        'Make': ['Makefile', 'GNUmakefile', 'makefile'],
        'CMake': 'CMakeLists.txt',
        'Autotools': ['configure', 'configure.in', 'configure.ac', 'Makefile.am'],
        'Ninja': 'build.ninja',
        'Meson': 'meson.build',
        'Bazel': ['BUILD', 'BUILD.bazel'],
        'Xmake': 'xmake.lua',
        'Build2': 'manifest',
        'Python': 'setup.py',
        'Vcpkg': 'vcpkg.json',
        'Shell': 'build.sh',
        'Scons': ['SConstruct', 'SConscript'],
        'Premake5': 'premake5.lua'
        
    }
    build_system_info = {
        'Make': [],
        'CMake': [],
        'Autotools': [],
        'Bazel': [],
        'Ninja': [],
        'MSBuild': [],
        'Meson': [],
        'Bazel': [],
        'Xmake': [],
        'Build2': [],
        'Python': [],
        'Vcpkg': [],
        'Shell': [],
        'Scons': [],
        'Premake5': []
    }
    for root, dirs, files in os.walk(project_dir):
        for build_system, build_file in BUILD_FILES.items():
            if isinstance(build_file, list):
                for bf in build_file:
                    if bf in files:
                        build_system_info[build_system].append(os.path.join(root, bf))
            else:
                if build_file in files:
                    build_system_info[build_system].append(os.path.join(root, build_file))
    
    not_empty_build_system_info = {k: v for k, v in build_system_info.items() if v}


    for k,v in not_empty_build_system_info.items():
        relative_path = [remove_prefix(v_item, project_dir+'/') for v_item in v]
        sorted_v = sorted(relative_path, key=lambda path: path.count('/'))
        not_empty_build_system_info[k] = sorted_v[0]

    return not_empty_build_system_info

def order_build_system(project_dir):
    logger = logging.getLogger(__name__)
    
    build_system_info = extract_build_system(project_dir)
    sorted_build_system_info = dict(sorted(build_system_info.items(), key=_candidate_priority))

    if sorted_build_system_info:
        no_1_build_system = next(iter(sorted_build_system_info.items()))
        if (
            _build_system_priority(no_1_build_system[0], no_1_build_system[1]) <= 0
            and _path_priority(no_1_build_system[1])[0] == 0
            and no_1_build_system[1].count('/') == 0
        ):
            return no_1_build_system

        llm_choose_build_system = llm_help_choose_build_system(sorted_build_system_info, os.path.basename(project_dir))
        return llm_choose_build_system
    else:
        logger.error(f'There are no build system detected in {project_dir}.')
        return (None, None)
