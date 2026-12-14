from os import PathLike
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from compyct.definitions.testbench import Model
    from compyct.definitions.param_schema import ParamSchema, ParamPatch
    from compyct.proj_man.state import StateStack

class Project():
    def get_model(self, model_id: str) -> Model:
        raise NotImplementedError()
    def get_state(self, model_id: str) -> StateStack:
        raise NotImplementedError()

class ModelParamSaver[PS:ParamSchema]():
    def save(self, patch: ParamPatch[PS], file_path: PathLike|str|None): raise NotImplementedError()
    def load(self, file_path: PathLike|str|None) -> ParamPatch[PS]: raise NotImplementedError()

class ProjectModelParamSaver():
    def __init__(self, project: Project, model_id: str):
        self.project = project
        self.model_id = model_id

class StandaloneModelParamSaver[PS:ParamSchema](ModelParamSaver[PS]):
    def __init__(self, param_schema: PS):
        self.param_schema = param_schema
    def save_custom(self, patch: ParamPatch[PS], file_path: PathLike|str|None):
        assert file_path is not None, "For saving params without a project, file_path must be provided"
        patch.save(file_path)
    def load_custom(self, file_path: PathLike|str|None) -> ParamPatch[PS]:
        assert file_path is not None, "For loading params without a project, file_path must be provided"
        return self.param_schema.load_patch(file_path)
        