import multiprocessing as mp
import os

from cxxcrafter import CXXCrafter
from debug import load_issue_instance
from utils import save_pipeline_result


def run_with_file_list(file_path: str, processes: int = 10):
    with open(file_path, "r", encoding="utf-8") as f:
        repos = [line.strip() for line in f if line.strip()]

    built_repos = set(os.listdir("build_solution_base")) if os.path.exists("build_solution_base") else set()
    repos = [repo for repo in repos if os.path.basename(repo) not in built_repos]

    with mp.Pool(processes=processes) as pool:
        pool.map(build_one_repo, list(reversed(repos)))


def build_one_repo(repo_path: str):
    issue_instance = load_issue_instance(repo_path)
    crafter = CXXCrafter(repo_path, issue_instance)
    pipeline_result = crafter.run_pipeline()
    result_path = pipeline_result.output_path or save_pipeline_result(pipeline_result)
    print(
        pipeline_result.project_name,
        pipeline_result.final_status,
        pipeline_result.failure_category,
        result_path,
    )
    return pipeline_result.to_dict()


if __name__ == "__main__":
    repo_path = "data/deepin-anything"
    build_one_repo(repo_path)
