import os

from run import build_one_repo


def run_with_file_list(repos):
    built_repos = set(os.listdir("build_solution_base/oss100")) if os.path.exists("build_solution_base/oss100") else set()
    repos = [repo for repo in repos if os.path.basename(repo) not in built_repos]
    for repo in repos:
        build_one_repo(repo)


if __name__ == "__main__":
    file_list = [
        os.path.join("data/oss100", f)
        for f in os.listdir("data/oss100")
        if f not in {".DS_Store", "repo_link.txt"}
    ]
    run_with_file_list(file_list)
