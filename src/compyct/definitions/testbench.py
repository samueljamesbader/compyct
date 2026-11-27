from typing import TYPE_CHECKING, Generic, Optional, Self, TypeVar




if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit
    from InSpice.Spice.Simulation import Simulation
    from compyct.definitions.param_schema import ParamSchema, ParamPatch, ParamPatchLike

class BenchData: 
    dut: DUT

class Embedding:
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str], dut: DUT, model: Model) -> None:
        raise NotImplementedError("Embedding subclasses must implement add_to_circuit()")
class NilEmbedding(Embedding):
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str], dut: DUT, model: Model) -> None:
        dut.add_to_circuit(circuit, netmap, model)

class InstanceParams: pass 
class XtorInstanceParams:
    def norm_width(self) -> float|None: ...

class Model[PS: ParamSchema]:
    param_schema: PS
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str], iparams: ParamPatch) -> None:
        raise NotImplementedError("Model subclasses must implement add_to_circuit()")

class DUT:
    """A DUT represents a particular device to be tested."""
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model) -> None:
        raise NotImplementedError("DUT subclasses must implement add_to_circuit()")
    
class PDUT[PS: ParamSchema](DUT):
    iparams: ParamPatch[PS]
    def __init__(self, iparams: ParamPatchLike, ref:ParamSchema|Model|None=None):
        """A parameterized DUT.

        A parameterized DUT is defined by its instance parameters in the form of a ParamPatch.
        For convenience, a simple dict of parameter values can be supplied instead, and this
        constructor will use `ref` (an associated Model or ParamSchema) to construct the ParamPatch.
        If a ParamPatch is supplied for iparams, `ref` is ignored.
        """
        if not isinstance(iparams,ParamPatch):
            if isinstance(ref,Model):
                ref=ref.param_schema
            if isinstance(ref,ParamSchema):
                iparams=ref.make_partial_patch(**iparams)
            else: raise Exception("iparams is not a ParamPatch, "\
                  "and no ParamSchema or Model reference provided to interpret.")
        self.iparams = iparams
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model) -> None:
        model.add_to_circuit(circuit, netmap, self.iparams)
class XtorDUT[PS: XtorParamSchema](PDUT):
    def norm_width(self) -> float|None:
        return self.iparams.param_schema.norm_width(self.iparams)

from compyct.definitions.param_schema import ParamSchema, ParamPatch
class XtorParamSchema(ParamSchema):
    
    def __init__(self,*args, norm_width_expr:str|None = None,**kwargs):
        super().__init__(*args,**kwargs)
        self.setup_expr('norm_width',norm_width_expr)

    def norm_width(self, patch: ParamPatch[Self]) -> float|None:
        return self.eval_expr('norm_width',patch=patch)


#PS=TypeVar("PS",bound='XtorParamSchema',covariant=True)
#class XtorParamPatch(ParamPatch,Generic[PS]):
#    param_schema: XtorParamSchema
#    def norm_width(self): return self.param_schema.norm_width(self)

class TestBench:
    def __init__(self, name:str, embedding: Embedding=NilEmbedding()):
        self.name:str = name
        self.embedding = embedding

    def with_DUT(self, dut: DUT) -> ConnectedTestBench:
        return ConnectedTestBench(self, dut)

    @classmethod
    def like_data(cls, data: BenchData, *args, **kwargs) -> Self:
        raise NotImplementedError("TestBench subclasses must implement like_data()")
    
    def get_simulation(self, dut: DUT, model: Model) -> Simulation:
        raise NotImplementedError("TestBench must implement get_simulation()")

class TestBenchTemplate[TB: TestBench]:
    def __init__(self, tbclass:type[TB], *args, **kwargs):
        self.tbclass = tbclass
        self.args = args
        self.kwargs = kwargs
    def bind(self, data: BenchData) -> ConnectedTestBench[TB]:
        return self.tbclass.like_data(data, *self.args, **self.kwargs).with_DUT(data.dut)

class ConnectedTestBench[TB: TestBench]:
    def __init__(self, testbench: TB, dut: DUT):
        self.testbench = testbench
        self.dut = dut

    def get_simulation(self, model: Model) -> Simulation:
        return self.testbench.get_simulation(self.dut, model)
