from os import PathLike
from pathlib import Path
from typing import Any

type YAMLLike = str | PathLike

def as_yaml_dict(yamllike: YAMLLike) -> dict[str,Any]:
    """Load a YAML mapping from a file path, a YAML string, or a ready-made dict.

    A str ending in .yaml/.yml is treated as a path; any other str is parsed as YAML.
    Raises ValueError if the input is of an unsupported type or the YAML isn't a mapping.
    """
    import yaml
    if isinstance(yamllike,str) and (yamllike.endswith(".yaml") or yamllike.endswith(".yml")):
        yamllike=Path(yamllike)
    if isinstance(yamllike,PathLike):
        with open(yamllike,'r') as f: yamldict=yaml.safe_load(f) or {}
    elif isinstance(yamllike,str):    yamldict=yaml.safe_load(yamllike)
    elif isinstance(yamllike,dict):   yamldict=yamllike or {}
    else: raise ValueError("Argument must be a Path (or str) to a .yaml/.yml,"\
                           " or a yaml string, or a pre-processed yaml dict."\
                           f" Received {yamllike}")
    if not isinstance(yamldict,dict):
        raise ValueError(f"Invalid paramschema yaml file/string: {str(yamllike)}")
    return yamldict



def get_required_variables(expr: str) -> set[str]:
    import ast; tree = ast.parse(expr, mode='eval')
    
    # Extract variable names that are loaded
    variables = {
        node.id 
        for node in ast.walk(tree) 
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    
    # Exclude built-in functions (use the builtins module, not __builtins__,
    # which is a dict rather than the module when not in __main__)
    import builtins
    return variables - set(dir(builtins))