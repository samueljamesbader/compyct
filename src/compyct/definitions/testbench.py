from typing import TYPE_CHECKING, Any, Collection, Generic, Optional, Self, TypeVar, Sequence

if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit, SubCircuit, Simulation
    from InSpice.Probe.WaveForm import Analysis
    from compyct.simulation.repeater import Repeater
    from compyct.definitions.param_schema import ParamSchema, ParamPatch, ParamPatchLike
    from compyct.definitions.param_schema import ParamPlace

class BenchData: 
    dut: DUT

class AlterableStructure:
    def __init__(self, alterable_objects: dict[tuple[ParamPlace,tuple[str,...]],frozenset[str]]):
        self._altos = alterable_objects

    def without(self, params: Collection[str]) -> Self:
        new_altos = {k:(v - set(params)) for k, v in self._altos.items()}.items()
        return type(self)({k:v for k,v in new_altos if v})

    def nested(self, inside: str) -> Self:
        return type(self)( {(k[0], (inside,*k[1])): v for k, v in self._altos.items()} )

    def __add__(self, other: Self) -> Self:
        if set(self._altos.keys()) & set(other._altos.keys()):
            raise NotImplementedError("Cannot add AlterableStructures with overlapping keys")
        return type(self)({**self._altos, **other._altos})

    def alterable_addresses(self, params: Collection[str])\
            -> dict[tuple[ParamPlace,tuple[str,...]],frozenset[str]] :
        return {k:v for k,v in self._altos.items() if any(p in v for p in params)}

    def __str__(self):
        s = ""
        for (p,aa), v in self._altos.items():
            s += f"{p}({'/'.join(aa)}): {', '.join(v)}\n"
        return s

class Embedding:
    def __init__(self, subckt_name: str = "embedding"):
        self.subckt_name = subckt_name
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str], dut: DUT, model: Model) -> AlterableStructure:
        from compyct.util.inspice_util import new_subcircuit
        #raise NotImplementedError("Might work but not tested yet!")

        # Name nets and define subcircuit
        inner_netmap = {k:self._to_outer_name(k) for i,(k,v) in enumerate(netmap.items())}
        circuit.subcircuit((subckt := new_subcircuit("embedding", *inner_netmap.values())))

        # Add contents to subcircuit
        alts_subckt, inner_netmap = self.populate_subcircuit_additions(subckt, inner_netmap)
        alts_dut = dut.add_to_circuit(circuit=subckt, netmap=inner_netmap, model=model)

        # Instantiate the subcircuit in the outer circuit
        from InSpice.Spice.BasicElement import SubCircuitElement
        inst = SubCircuitElement(circuit, "1", self.subckt_name,*netmap.values())

        # Return the combined alterable structure of the subcircuit and the DUT instance
        tmp=alts_subckt + alts_dut.nested(inst.name)
        print(tmp)
        return tmp
    
    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str]) -> tuple[AlterableStructure, dict[str,str]]:
        raise NotImplementedError("Embedding subclasses must implement populate_subcircuit()")

    def _to_outer_name(self, net: str) -> str:
        return f"{net}_outer"
    
class NilEmbedding(Embedding):
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], dut: DUT, model: Model) -> AlterableStructure:
        return dut.add_to_circuit(circuit, netmap, model)
    #def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str], dut: DUT, model: Model) -> tuple[AlterableStructure, dict[str,str]]:
    #    return AlterableStructure({}), netmap

class InstanceParams: pass 
class XtorInstanceParams:
    def norm_width(self) -> float|None: ...

class Model[PS: ParamSchema]:
    param_schema: PS
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str],
                       iparams: ParamPatchLike, override_mparams: ParamPatchLike = {}) -> AlterableStructure:
        raise NotImplementedError("Model subclasses must implement add_to_circuit()")

class DUT:
    """A DUT represents a particular device to be tested."""
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model) -> AlterableStructure:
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
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model) -> AlterableStructure:
        return model.add_to_circuit(circuit, netmap, self.iparams)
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
    
    def get_simulation(self, dut: DUT, model: Model) -> tuple[Simulation, AlterableStructure]:
        raise NotImplementedError("TestBench must implement get_simulation()")

    def process_raw_simulation_result(self, raw_result: dict[str,Analysis], dut: Any) -> Any:
        raise NotImplementedError("TestBench must implement process_raw_simulation_result()")

    def get_repeater(self, dut: DUT, model: Model) -> Repeater:
        return self.with_DUT(dut).get_repeater(model)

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

    def get_simulation(self, model: Model) -> tuple[Simulation, AlterableStructure]:
        return self.testbench.get_simulation(self.dut, model)

    def process_raw_simulation_result(self, raw_result: dict[str,Analysis]) -> Any:
        return self.testbench.process_raw_simulation_result(raw_result, dut=self.dut)

    def get_repeater(self, model: Model) -> Repeater:
        from compyct.simulation.repeater import Repeater
        simulation, alts = self.get_simulation(model)
        return Repeater.get_repeater(self, simulation, alts)
