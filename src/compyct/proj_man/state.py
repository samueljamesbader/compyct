from typing import TYPE_CHECKING
from dataclasses import dataclass


if TYPE_CHECKING:
    from compyct.definitions.param_schema import ParamSchema, ParamPatch
    from compyct.definitions.testbench import Result


class StateStack[PS:ParamSchema]:
    def __init__(self, param_schema: PS):
        self.param_schema = param_schema
        self._stack:list[StackElement[PS]]=[]
        self._current_index = -1

    def add_state(self, patch:ParamPatch[PS]):
        if self.has_forward():
            self._stack=self._stack[:(self._current_index+1)]
        self._stack.append(StackElement(patch=patch, results_by_tbid={}))
        self._current_index += 1

    def has_forward(self):
        return self._current_index<len(self._stack)-1
        
    def step_forward(self):
        self._current_index+=1

    def step_backward(self):
        self._current_index-=1

    def get_patch(self) -> ParamPatch[PS]:
        if self._current_index<0:
            raise Exception("No states loaded yet")
        return self._stack[self._current_index].patch

    def cache_result(self, tb_id: str, result: Result):
        self._stack[self._current_index].results_by_tbid[tb_id] = result

    def get_result(self, tb_id: str) -> Result|None:
        return self._stack[self._current_index].results_by_tbid.get(tb_id)

@dataclass
class StackElement[PS:ParamSchema]:
    patch: ParamPatch[PS]
    results_by_tbid: dict[str, Result]