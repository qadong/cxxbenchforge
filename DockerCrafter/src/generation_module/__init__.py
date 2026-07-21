import logging, shutil, os
import ast
import re
import time
from .template.reproduce_env_prompt_template import get_reproduce_env_prompt
from .template.option_parser_prompt_template import get_option_parser_prompt
from .template.base_image_prompt_template import get_base_image_prompt
from .template.prompt_template import get_initial_prompt, prompt_template_for_modification, prompt_template_for_reproduction_modification
from .template.autotools_prompt_template import get_autotools_prompt
from .utils import (
    extract_dockerfile_content,
    extract_missing_dependency_evidence,
    format_documented_dependency_context,
    resave_dockerfile,
    save_dockerfile,
    save_patch_files,
)
from llm.bot import create_bot
from issue_instance.github_issue_instance import IssueInstance
from config import get_dockerfile_fix_max_retries
import json
class DockerfileGenerator:
    def __init__(self, project_name, project_path, environment_requirement, dependency, docs, swebench_instance:IssueInstance=None):
        self.project_name = project_name
        self.project_path = project_path
        self.environment_requirement = environment_requirement
        self.dependency = dependency
        self.docs = docs
        self.swebench_instance = swebench_instance
        self.logger = logging.getLogger(__name__)
        self.logger.disabled = False

    def _project_dir(self):
        artifact_dir = getattr(self.swebench_instance, "artifact_dir", None)
        if artifact_dir:
            return artifact_dir
        artifact_name = getattr(self.swebench_instance, "instance_id", None) or self.project_name
        return os.path.join("dockerfile_playground", str(artifact_name).replace("/", "_"))
    def generate_system_prompt(self):
        self.logger.info('Generating system prompt...')
        documented_dependency_context = format_documented_dependency_context(
            self.project_path,
            getattr(self.swebench_instance, "ubuntu_version", "22.04"),
        )
        if self.swebench_instance is not None:
            self.swebench_instance.documented_dependency_context = documented_dependency_context
        if self.swebench_instance and self.swebench_instance.build_system_name == 'Autotools':
            self.logger.info('Using Autotools prompt template.')
            return get_autotools_prompt(self.project_name, self.project_path, self.environment_requirement, self.dependency, self.docs, self.swebench_instance)
        else:
            self.logger.info('Using default prompt template.')
            return get_initial_prompt(self.project_name, self.project_path, self.environment_requirement, self.dependency, self.docs, self.swebench_instance)

    def perform_inference(self, system_prompt):
        self.logger.info('Performing inference...')
        bot = create_bot(system_prompt, purpose="generation", default_provider="deepseek", default_model="deepseek-chat")
        return bot.inference()

    def extract_dockerfile(self, response):
        self.logger.info('Extracting Dockerfile content...')
        return extract_dockerfile_content(response)

    def check_dockerfile(self, dockerfile_content):
        if self._has_required_script_protocol(dockerfile_content):
            return dockerfile_content

        prompt = """
You are a senior DevOps engineer. Your task is to review and correct the following Dockerfile.
Ensure the final output is a complete and valid Dockerfile.

The Dockerfile to review is:
{dockerfile_content}

Please ensure the Dockerfile meets these strict requirements. If it doesn't, fix it:
1.  **Grouped Install Layers:** Use a small number of stable `apt-get update && apt-get install ... && rm -rf /var/lib/apt/lists/*` layers. Group related packages together instead of creating one `RUN apt-get install` per package.
2.  **No Redundancy:** Remove any duplicated `RUN` commands (e.g., multiple `RUN apt-get update`).
3.  **Correct Syntax:** All comments must start with `#` and be on their own line. Do not add comments at the end of command lines.
4.  **Script Creation:** The Dockerfile must create four scripts: `compile.sh`, `build_run.sh`, `test_run.sh`, and `fix_run.sh`.
    * `compile.sh` builds the clean baseline environment.
    * `build_run.sh` validates the clean baseline tree.
    * `test_run.sh` applies `test.patch` and executes the project's full test suite.
    * `fix_run.sh` applies both `fix.patch` and `test.patch`, then reruns the same full test suite.
5.  **Build Stage Execution:** The main body of the Dockerfile must **only** execute `compile.sh`. The other three scripts should only be created, not executed, during the image build process.
6.  **Patches:** The Dockerfile must copy both `/home/fix.patch` and `/home/test.patch`.
7.  **Final Output:** Return only the complete, corrected Dockerfile content inside a single markdown code block. Do not provide any explanations.
        """
        bot = create_bot(prompt, purpose="dockerfile_review", default_provider="deepseek", default_model="deepseek-chat")
        revised = self.extract_dockerfile(bot.inference(dockerfile_content))
        return revised or dockerfile_content

    def _has_required_script_protocol(self, dockerfile_content: str) -> bool:
        required_scripts = ("compile.sh", "build_run.sh", "test_run.sh", "fix_run.sh")
        if not all(script in dockerfile_content for script in required_scripts):
            return False
        if "COPY ./fix.patch /home/fix.patch" not in dockerfile_content:
            return False
        if "COPY ./test.patch /home/test.patch" not in dockerfile_content:
            return False
        if "RUN /home/compile.sh" not in dockerfile_content:
            return False
        forbidden_runs = ("RUN /home/build_run.sh", "RUN /home/test_run.sh", "RUN /home/fix_run.sh")
        if any(item in dockerfile_content for item in forbidden_runs):
            return False
        script_sections = {
            "compile.sh": ("git checkout",),
            "build_run.sh": ("git checkout",),
            "test_run.sh": ("/home/test.patch",),
            "fix_run.sh": ("/home/test.patch", "/home/fix.patch"),
        }
        for script_name, required_tokens in script_sections.items():
            block = self._extract_script_block(dockerfile_content, script_name)
            if not block:
                return False
            if not all(token in block for token in required_tokens):
                return False
        chmod_targets = ("compile.sh", "build_run.sh", "test_run.sh", "fix_run.sh")
        if not all(f"chmod +x /home/{target}" in dockerfile_content for target in chmod_targets):
            return False
        return True

    @staticmethod
    def _extract_script_block(dockerfile_content: str, script_name: str) -> str:
        pattern = re.compile(rf"/home/{re.escape(script_name)}.*?(?:RUN chmod \+x|$)", re.DOTALL)
        match = pattern.search(dockerfile_content)
        return match.group(0) if match else ""
    
    def generate_dockerfile(self):
        self.logger.info('Starting Dockerfile generation process...')
        system_prompt = self.generate_system_prompt()

        response = self.perform_inference(system_prompt)
        dockerfile_content = self.extract_dockerfile(response)
        changed_dockerfile = self.check_dockerfile(dockerfile_content)
        if changed_dockerfile is not None:
            dockerfile_content = changed_dockerfile

        # Create dockerfile playground directory
        project_dir = self._project_dir()

        save_dockerfile(project_dir, dockerfile_content)
        save_patch_files(
            project_dir,
            fix_patch_content=getattr(self.swebench_instance, "golden_patch", None),
            test_patch_content=getattr(self.swebench_instance, "test_patch", None),
        )
        self.logger.info('Starting Copying the Repo to Dockerfile_Playground')
        temp = os.path.join(project_dir, self.project_name)
        if not os.path.exists(temp): shutil.copytree(self.project_path, temp)
        self.logger.info('Finish Copying')
        self.logger.info('Finish generating the initial dockerfile')
    

# class DockerfileModifier:
#     def __init__(self):
#         self.logger = logging.getLogger(__name__)
#         self.logger.info('Begin to modify the dockerfile')
#         # self.bot = GPTBot(prompt_template_for_modification)

#         self.bot = DeepSeekBot(prompt_template_for_modification)
#     def generate_prompt(self, dockerfile_path, error_message):
#         dockerfile_content = open(dockerfile_path, "r").read()
#         return dockerfile_content

    
#     def modify_dockerfile(self, dockerfile_path, error_message, swebench_instance:IssueInstance=None):
#         """
#         """
#         dockerfile_content = self.generate_prompt(dockerfile_path, error_message)
#         response = self.bot.inference(dockerfile_content +"\n*2" +error_message)
#         if '```dockerfile' in response.lower():
#             dockerfile_content = extract_dockerfile_content(response)
#             resave_dockerfile(dockerfile_path, dockerfile_content)
        
class DockerfileModifier:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info('DockerfileModifier initialized.')
        self.build_fix_system_prompt = prompt_template_for_modification
        self.reproduction_fix_system_prompt = prompt_template_for_reproduction_modification

    def generate_prompt(self, dockerfile_path, error_message):
        dockerfile_content = open(dockerfile_path, "r").read()
        return dockerfile_content

    
    # def modify_dockerfile(self, dockerfile_path, error_message, swebench_instance:IssueInstance=None):
    #     """
    #     """
    #     dockerfile_content = self.generate_prompt(dockerfile_path, error_message)
    #     response = self.build_fix_bot.inference(dockerfile_content +"\n*2" +error_message)
    #     if '```dockerfile' in response.lower():
    #         dockerfile_content = extract_dockerfile_content(response)
    #         resave_dockerfile(dockerfile_path, dockerfile_content)


    def modify_dockerfile(self, dockerfile_path, error_message, swebench_instance:IssueInstance=None):
        """
        Modifies the Dockerfile based on a build failure.
        This method implements a retry mechanism to handle cases where the initial response does not yield a valid
        """
        dockerfile_content_prompt = self.generate_prompt(dockerfile_path, error_message)
        compile_options_graph = getattr(swebench_instance, "compile_options", {}) if swebench_instance else {}
        build_option_hints = getattr(swebench_instance, "build_option_hints", []) if swebench_instance else []
        dependency_graph_summary = getattr(swebench_instance, "dependency_graph_summary", []) if swebench_instance else []
        compile_options_text = getattr(swebench_instance, "compile_options_text", "") if swebench_instance else ""
        issue_description = getattr(swebench_instance, "issue_description", "") if swebench_instance else ""
        documented_dependency_context = getattr(swebench_instance, "documented_dependency_context", "") if swebench_instance else ""
        missing_dependency_evidence = extract_missing_dependency_evidence(error_message)
        user_message = f"""
Original Dockerfile:
```dockerfile
{dockerfile_content_prompt}
```

Build error message:
```
{error_message}
```

Issue description:
'''
{issue_description}
'''

Relevant build option summary:
```json
{json.dumps(build_option_hints or compile_options_graph, indent=2, ensure_ascii=False)}
```

Dependency-aware COG summary:
```json
{json.dumps(dependency_graph_summary, indent=2, ensure_ascii=False)}
```

Use dependency requirements with `condition_status: active_by_default` before inactive alternatives. Do not replace a versioned Qt6 requirement with Qt5 packages unless the build options explicitly disable the Qt6 path.

Raw build option output:
```text
{compile_options_text[:4000]}
```

Documented Ubuntu dependency guidance from the repository:
```text
{documented_dependency_context[:5000]}
```

Missing dependency evidence extracted from the current build failure:
```json
{json.dumps(missing_dependency_evidence, indent=2, ensure_ascii=False)}
```
"""
        
        max_retries = get_dockerfile_fix_max_retries()
        attempt = 0                    # 初始化尝试次数计数器
        dockerfile_content = None      # 初始化为 None，以便启动循环

        while dockerfile_content is None and attempt < max_retries:
            attempt += 1 # 先增加尝试次数
            logging.info(f"Attempting to fix Dockerfile... (Attempt {attempt}/{max_retries})")
            bot = create_bot(
                self.build_fix_system_prompt,
                purpose="build_fix",
                default_provider="deepseek",
                default_model="deepseek-chat",
            )
            response = bot.inference(user_message)
            dockerfile_content = extract_dockerfile_content(response)
            if dockerfile_content is None:
                parsed = self._extract_json_dockerfile(response)
                if parsed:
                    dockerfile_content = parsed


            if dockerfile_content is None and attempt < max_retries:
                logging.info("Failed to extract a valid Dockerfile. Retrying...")

                time.sleep(1)

        if dockerfile_content is not None:
            resave_dockerfile(dockerfile_path, dockerfile_content)
            logging.info(f"Dockerfile '{dockerfile_path}' has been successfully modified and saved.")
            return True
        else:

            logging.error(f"Failed to get a valid Dockerfile fix after {max_retries} attempts.")
            return False



    def modify_for_verification_failure(self, dockerfile_path: str, verification_results: dict, swebench_instance: IssueInstance):
        """
        Modifies the Dockerfile based on a verification failure.
        This is where the new prompt template is instantiated.
        """
        self.logger.info("Attempting to fix a verification failure...")
        with open(dockerfile_path, "r") as f:
            dockerfile_content = f.read()

        # 1. 准备 prompt 需要的所有输入数据
        prompt_inputs = {
            "project_name": swebench_instance.project_name,
            "dockerfile_content": dockerfile_content,
            "issue_description": swebench_instance.issue_description,
            "compile_options": swebench_instance.compile_options,
            "build_option_hints": getattr(swebench_instance, "build_option_hints", []) or [],
            "dependency_graph_summary": getattr(swebench_instance, "dependency_graph_summary", []) or [],
            "compile_options_text": getattr(swebench_instance, "compile_options_text", "") or "",
            "verify_result_reason": verification_results.get('reason', 'No reason provided.'),
            "issue_base_commit": swebench_instance.issue_base_commit,
            "verify_result_test_case_list": json.dumps(verification_results.get('test_case_details', []), indent=4),
            "documented_dependency_context": getattr(swebench_instance, "documented_dependency_context", "") or "",
        }

        system_prompt = self.reproduction_fix_system_prompt
        user_message = f"""
Project Name: {prompt_inputs["project_name"]}
Issue Description:
'''
{prompt_inputs["issue_description"]}
'''

Base Commit: {prompt_inputs["issue_base_commit"]}

Relevant Build Option Summary:
```json
{json.dumps(prompt_inputs["build_option_hints"] or prompt_inputs["compile_options"], indent=2, ensure_ascii=False)}
```

Dependency-aware COG Summary:
```json
{json.dumps(prompt_inputs["dependency_graph_summary"], indent=2, ensure_ascii=False)}
```

Use dependency requirements with `condition_status: active_by_default` before inactive alternatives. Do not replace a versioned Qt6 requirement with Qt5 packages unless the build options explicitly disable the Qt6 path.

Raw Build Option Output:
```text
{prompt_inputs["compile_options_text"][:4000]}
```

Documented Ubuntu dependency guidance from the repository:
```text
{prompt_inputs["documented_dependency_context"][:5000]}
```

Verification Failure Reason:
{prompt_inputs["verify_result_reason"]}

Verification Test Case Details:
```json
{prompt_inputs["verify_result_test_case_list"]}
```

Original Dockerfile:
```dockerfile
{prompt_inputs["dockerfile_content"]}
```
"""
        bot = create_bot(
            system_prompt,
            purpose="verification_fix",
            default_provider="deepseek",
            default_model="deepseek-chat",
        )
        response = bot.inference(user_message)

        new_dockerfile_content = extract_dockerfile_content(response)
        if new_dockerfile_content is None:
            new_dockerfile_content = self._extract_json_dockerfile(response)
        if new_dockerfile_content:
            resave_dockerfile(dockerfile_path, new_dockerfile_content)
            self.logger.info("Verification-failure Dockerfile fix saved.")
            return True
        self.logger.error("Failed to extract Dockerfile content for verification failure fix.")
        return False

    @staticmethod
    def _extract_json_dockerfile(response_text: str) -> str | None:
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        candidate = None
        if json_match:
            candidate = json_match.group(1)
        else:
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = response_text[start:end + 1]
        if not candidate:
            return None
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(candidate)
            except Exception:
                return None
        if isinstance(parsed, dict):
            dockerfile = parsed.get("dockerfile")
            if isinstance(dockerfile, str) and dockerfile.strip():
                return dockerfile.strip()
        return None
