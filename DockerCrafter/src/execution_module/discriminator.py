from llm.bot import create_bot
from .utils import extract_json_content, remove_ansi_escape_sequences
import ast
import os, logging


def _normalize_execution_message(message, tail: int | None = None) -> str:
    if isinstance(message, str):
        normalized = message
    elif isinstance(message, list):
        normalized = "".join(
            item.get("stream", "")
            for item in message
            if isinstance(item, dict) and "stream" in item
        )
    else:
        normalized = str(message or "")

    if tail is not None and len(normalized) >= tail:
        normalized = normalized[-tail:]
    return normalized


def _parse_build_check_response(response: str) -> tuple[bool, str | None]:
    content = extract_json_content(response)
    try:
        parsed = ast.literal_eval(content)
    except (SyntaxError, ValueError):
        return False, f"Build check response did not contain a parseable tuple: {response}"
    if (
        isinstance(parsed, tuple)
        and len(parsed) == 2
        and isinstance(parsed[0], bool)
        and (parsed[1] is None or isinstance(parsed[1], str))
    ):
        return parsed
    return False, f"Build check response had unexpected shape: {response}"

def build_success_check(dockerfile_path, message):
    with open(os.path.join(dockerfile_path,'Dockerfile'), "r") as f:
        dockerfile = f.read()
    message = _normalize_execution_message(message, tail=100)
    
    system_prompt = f"""
        Please verify if the Dockerfile successfully builds the project by examining both the Dockerfile and its output execution messages to confirm the success of the build.  If the build is not successful, provide the reason and advice on how to modify it.
        Inputs:
        - Dockerfile content: {dockerfile}
        - Output message: {message}

        Outputs:
        Return a JSON tuple with two elements. The first element is a boolean indicating whether the build was successful. The second element is a string with the reason and advice if the build was not successful (or None if the build was successful).
        The output format should be:
        ```json
        (True, None)
        ```
        or
        ```json
        (False, "<Reason and Advice>")
        ```

        If the build is successful, simply return ```json\n(True, None)\n```.
        If the build is not successful, return ```json\n(False, <Reason and Advice>)\n```.
    """
    bot = create_bot(system_prompt, purpose="build_check", default_provider="openai", default_model="gpt-4o")
    response = bot.inference()
    return _parse_build_check_response(response)


def build_success_check_2(dockerfile_path, message, build_system_name):
    logger = logging.getLogger(__name__)
    logger.disabled = False

    logger.info(f"build_success_check executing...")
    with open(os.path.join(dockerfile_path, 'Dockerfile'), "r") as f:
        dockerfile = f.read()
    logger.info(f"THE DOCKERFILE CONTENT IS :\n{dockerfile}\n\nTHE ORIGINAL EXECUTION MESSAGE IS:\n{message}\n")

    message = _normalize_execution_message(message, tail=200)
    filtered_lines = [line for line in message.split('\n') if 'Successful' not in line]

    message = '\n'.join(filtered_lines)
    cleaned_message = remove_ansi_escape_sequences(message)

    logger.info(f"THE CLEANED EXECUTION MESSAGE IS:\n{cleaned_message}\n")

    with open(os.path.join(dockerfile_path, 'cleaned_message.txt'), 'w', encoding='utf-8') as file:
        file.write(cleaned_message)

    system_prompt = f"""
            Determine whether the Dockerfile successfully built the project.

            Judge based on the actual build outcome and the execution log. Treat a build as successful only if the log indicates the project really compiled/linked/generated the expected build output for the {build_system_name} build flow. If the log is empty, truncated, or inconclusive, return failure and explain what evidence is missing.

            Inputs:
            - Dockerfile content: {dockerfile}
            - Execution message: {cleaned_message}

            Output:
            Return exactly one JSON tuple:
            ```json
            (True, None)
            ```
            or
            ```json
            (False, "<concise reason and advice>")
            ```
        """

    # ablation:deepseek
    bot = create_bot(system_prompt, purpose="build_check", default_provider="openai", default_model="gpt-4o")
    response = bot.inference2()
    # bot = DeepSeekBot(system_prompt)
    # response = bot.inference('')

    logger.info(f"THE RESPONSE IS:\n{response}\n")

    return _parse_build_check_response(response)

def build_success_check_reflection(dockerfile_path, message, build_system_name):
    logger = logging.getLogger(__name__)
    logger.disabled = False

    logger.info(f"build_success_reflection executing...")
    with open(os.path.join(dockerfile_path, 'Dockerfile'), "r") as f:
        dockerfile = f.read()

    message = _normalize_execution_message(message, tail=200)
    filtered_lines = [line for line in message.split('\n') if 'Successful' not in line]

    message = '\n'.join(filtered_lines)
    cleaned_message = remove_ansi_escape_sequences(message)

    system_prompt = f"""
=======Background Knowledge=======
A software engineer is building a project. He has written and executed a Dockerfile, and based on the execution messages of the Dockerfile, he determines whether the project has indeed been successfully built.
His criteria for judgment are as follows, and only when both criteria are met simultaneously does he conclude that the Dockerfile has successfully built the project:
Static Criterion: The Dockerfile must effectively execute the build commands of {build_system_name}.
Dynamic Criterion: The execution message must include content indicative of the build process, such as "[ 3%] Building CXX object..".
Based on the aforementioned criteria, he has determined that the Dockerfile has successfully built the project.

=======Requirement=======
Please evaluate whether his judgment strictly adheres to the two criteria, taking into account the content of the Dockerfile, the execution messages, and the name of the project build system.``.
            
=======Inputs:=======
- Dockerfile content: {dockerfile}
- Execution message: {cleaned_message}
- Build system name: {build_system_name}

=======Outputs=======
Return a JSON tuple with two elements. The first element is a boolean indicating whether the build was successful. The second element is a string with the reason and advice if the build was not successful (or None if the build was successful).
The output format should be:
```json
(True, None)
```
or
```json
(False, "<Reason and Advice>")
```
If the build is successful, simply return ```json\n(True, None)\n```.
If the build is not successful, return ```json\n(False, <Reason and Advice>)\n```.
            """

    # ablation:deepseek
    bot = create_bot(system_prompt, purpose="build_reflection", default_provider="openai", default_model="gpt-4o")
    response = bot.inference2()
    # bot = DeepSeekBot(system_prompt)
    # response = bot.inference('')

    logger.info(f"THE RESPONSE IS:\n{response}\n")

    return _parse_build_check_response(response)
