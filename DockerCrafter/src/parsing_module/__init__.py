import os
import logging
from .environment_parser import extract_environment_requirement
from .compile_options_parser import get_build_options, get_build_options_as_str
from .dependency_parser import extract_dependencies
from .dependency_graph import build_dependency_graph, enrich_compile_option_graph
from .doc_parser import match_doc


def parser(project_path):
    """
    The parsing module of CXXCrafter.
    args:
        + project_path
    
    """
    logger = logging.getLogger(__name__)

    if not os.path.exists(project_path):
        logger.info("Wroing project path!")
        
    project_name = os.path.basename(project_path)
    environment_requirement, build_system_name, entry_file = extract_environment_requirement(project_path)
    dependencies = extract_dependencies(project_path)
    try: 
        docs = match_doc(project_path)
    except Exception as e:
        logger.error(e)
        docs = ""
    return project_name, project_path, environment_requirement, build_system_name, entry_file, dependencies, docs


__all__ = [
    "extract_environment_requirement",
    "extract_dependencies",
    "build_dependency_graph",
    "enrich_compile_option_graph",
    "get_build_options",
    "get_build_options_as_str",
    "match_doc",
    "parser",
]
