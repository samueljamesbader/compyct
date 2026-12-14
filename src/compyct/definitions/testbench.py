from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Collection, Final, Generic, Optional, Self, TypeVar, Sequence, cast

import msgspec

if TYPE_CHECKING:
    from compyct.util.serialize import Format
    from compyct.util.inspice_util import Circuit, SubCircuit, Simulation
    from InSpice.Probe.WaveForm import Analysis
    from compyct.simulation.repeater import Repeater
    from compyct.definitions.param_schema import ParamSchema, ParamPatch, ParamPatchLike
    from compyct.definitions.param_schema import ParamPlace, ParamDefLike
    from collections.abc import Iterable, Mapping
    from matplotlib.axes import Axes
    from compyct.definitions.plotting import PlotSeries, PlotUpdaterMPL
    type RawResult = dict[str,Analysis]

class BenchData: 
    dut: DUT

class UnalterableParameterException(Exception): pass

class AlterableStructure:
    def __init__(self, alterable_objects: dict[tuple[ParamPlace,tuple[str|Callable[...,str],...]],frozenset[str]]):
        self._altos = alterable_objects

    def without(self, params: Collection[str]) -> Self:
        new_altos = {k:(v - set(params)) for k, v in self._altos.items()}.items()
        return type(self)({k:v for k,v in new_altos if v})

    def with_locked(self, params: Collection[str], message: str) -> Self:
        def locker() -> str: raise UnalterableParameterException(message)
        setparams = set(params)
        new_altos_unlocked = {k:(v - setparams) for k, v in self._altos.items()}.items()
        new_altos_locked = {(k[0], (locker,*k[1])):(v & setparams) for k, v in self._altos.items()}.items()
        combined_altos = {k:v for k,v in new_altos_unlocked if v}|{k:v for k,v in new_altos_locked if v}
        return type(self)(combined_altos)

    def nested(self, inside: str) -> Self:
        return type(self)( {(k[0], (inside,*k[1])): v for k, v in self._altos.items()} )

    def __add__(self, other: Self) -> Self:
        if set(self._altos.keys()) & set(other._altos.keys()):
            raise NotImplementedError("Cannot add AlterableStructures with overlapping keys")
        return type(self)({**self._altos, **other._altos})

    def alterable_addresses(self, params: Collection[str])\
            -> dict[tuple[ParamPlace,tuple[str,...]],frozenset[str]] :
        return {(pp,tuple((apart if isinstance(apart, str) else apart()) for apart in addr)):prms
                for (pp,addr),prms in self._altos.items() if any(p in prms for p in params)}

    def __str__(self):
        s = ""
        for (p,aa), v in self._altos.items():
            s += f"{p}({'/'.join((str(a) for a in aa))}): {', '.join(v)}\n"
        return s

class Embedding:
    def __init__(self, subckt_name: str = "embedding"):
        self.subckt_name = subckt_name
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str], dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> AlterableStructure:
        from compyct.util.inspice_util import new_subcircuit
        #raise NotImplementedError("Might work but not tested yet!")

        # Name nets and define subcircuit
        inner_netmap = {k:self._to_outer_name(k) for i,(k,v) in enumerate(netmap.items())}
        circuit.subcircuit((subckt := new_subcircuit("embedding", *inner_netmap.values())))

        # Add contents to subcircuit
        alts_subckt, inner_netmap = self.populate_subcircuit_additions(subckt, inner_netmap)
        alts_dut = dut.add_to_circuit(circuit=subckt, netmap=inner_netmap, model=model,
                                      override_mparams=override_mparams)

        # Instantiate the subcircuit in the outer circuit
        from InSpice.Spice.BasicElement import SubCircuitElement
        inst = SubCircuitElement(circuit, "1", self.subckt_name,*netmap.values())

        # Return the combined alterable structure of the subcircuit and the DUT instance
        return alts_subckt + alts_dut.nested(inst.name)
    
    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str]) -> tuple[AlterableStructure, dict[str,str]]:
        raise NotImplementedError("Embedding subclasses must implement populate_subcircuit_additions()")

    def _to_outer_name(self, net: str) -> str:
        return f"{net}_outer"
    
class NilEmbedding(Embedding):
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> AlterableStructure:
        return dut.add_to_circuit(circuit, netmap, model, override_mparams=override_mparams)
    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str]) -> tuple[AlterableStructure, dict[str,str]]:
        return AlterableStructure({}), netmap

class InstanceParams: pass 
class XtorInstanceParams:
    def norm_width(self) -> float|None: ...

class Model[PS: ParamSchema = ParamSchema]:
    def __init__(self, model_name: str, term_order: list[str], param_schema: PS):
        self.model_name = model_name
        self.term_order = term_order
        self.param_schema: Final[PS] = param_schema

    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str],
                       iparams: ParamPatchLike, override_mparams: ParamPatchLike = {},
                       name: str|None = None) -> AlterableStructure:
        raise NotImplementedError("Model subclasses must implement add_to_circuit()")

    def get_dut(self, iparams:ParamPatchLike = {}) -> PDUT:
        return PDUT(iparams, ref=self)

    def netlist_example(self) -> str:
        from compyct.util.inspice_util import new_circuit
        circ = new_circuit(f'{self.model_name}_example')
        dut = self.get_dut()
        netmap = {t: t for t in self.term_order}
        dut.add_to_circuit(circ, netmap, self, {})
        return str(circ)


    @staticmethod
    def from_populate_function(term_order: list[str]):
        """Build a model given a function to populate the model's subcircuit.

        The decorator factory takes the terminal order of the model as an argument.

        The decorated function should take the following positional argument:
            circuit: the circuit onto which to populate components

        And then the model-specific parameters, type-annotated, as keyword arguments.
        All arguments must have default values and be type-annotated as float, int, or str.
        The arguments will become the instance parameters of the model.
        """
        import inspect
        from annotationlib import Format
        def build_model(func:Callable) -> Model:
            # Inspect the function arguments
            sig = inspect.signature(func, annotation_format=Format.FORWARDREF)
            params = list(sig.parameters.values())
            assert params and params[0].name == "circuit", \
                "First argument of populate function must be named 'circuit', " \
                f"got {f"'{params[0].name}'" if params else 'no arguments'}"

            # Build a ParamSchema from the remaining (model-specific) arguments
            pdict: dict[str, ParamDefLike] = {}
            for param in params[1:]:
                dtype = param.annotation
                if dtype not in (float, int, str):
                    raise TypeError(f"Parameter '{param.name}' of {func.__name__} must be annotated "
                                    f"as float, int, or str, got {dtype!r}")
                if param.default is inspect.Parameter.empty:
                    raise TypeError(f"Parameter '{param.name}' of {func.__name__} must have a default value")
                pdict[param.name] = ParamDef(default=dtype(param.default), dtype=dtype)
            param_schema = ParamSchema(func.__name__, pdict)

            class ModelFromFunc(Model):
                def __init__(self):
                    super().__init__(func.__name__, term_order, param_schema)
                    self.populate_func = func
                def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str],
                       iparams: ParamPatchLike, override_mparams: ParamPatchLike = {}, name: str|None = None) -> AlterableStructure:
                    from compyct.util.inspice_util import new_subcircuit
                    from compyct.definitions.param_schema import ParamPlace
                    name = name or "1"
                    if len(override_mparams) > 0:
                        raise NotImplementedError(f"{self.model_name} has no MODEL parameters, only INSTANCE parameters.")

                    # Build the subcircuit
                    circuit.subcircuit((subckt := new_subcircuit(self.model_name, *self.term_order, **param_schema.get_defaults_patch())))
                    self.populate_func(subckt)

                    # Instantiate the subcircuit in the outer circuit
                    from InSpice.Spice.BasicElement import SubCircuitElement
                    inst = SubCircuitElement(circuit, name, self.model_name,*[netmap[t] for t in self.term_order],**iparams)

                    return AlterableStructure({(ParamPlace.INSTANCE,(inst.name,)): frozenset(self.param_schema.get_instance_params())})

            return ModelFromFunc()
        return build_model

class XtorModel[PS: XtorParamSchema = XtorParamSchema](Model[PS]):
    def get_dut(self, iparams:ParamPatchLike[PS] = {}) -> XtorDUT[PS]:
        return XtorDUT(iparams=iparams,ref=self)

class DUT:
    """A DUT represents a particular device to be tested."""
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model,
                       override_mparams: ParamPatchLike = {}) -> AlterableStructure:
        raise NotImplementedError("DUT subclasses must implement add_to_circuit()")
    
class PDUT[PS: ParamSchema](DUT):
    iparams: ParamPatch[PS]
    def __init__(self, iparams: ParamPatchLike[PS], ref:PS|Model[PS]|None=None):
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
                iparams=cast('PS',ref).make_partial_patch(**iparams)
            else: raise Exception("iparams is not a ParamPatch, "\
                  "and no ParamSchema or Model reference provided to interpret.")
        self.iparams = iparams
    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], model: Model,
                       override_mparams: ParamPatchLike = {}) -> AlterableStructure:
        return model.add_to_circuit(circuit, netmap, self.iparams, override_mparams=override_mparams)
class XtorDUT[PS: XtorParamSchema = XtorParamSchema](PDUT[PS]):
    def norm_width(self) -> float|None:
        return self.iparams.param_schema.norm_width(self.iparams)

from compyct.definitions.param_schema import ParamSchema, ParamPatch, ParamDef
class XtorParamSchema(ParamSchema):
    
    def __init__(self,*args, norm_width_expr:str|None = None,**kwargs):
        super().__init__(*args,**kwargs)
        self.norm_width_params: list[str] = self.setup_expr('norm_width',norm_width_expr)
        """Names of the parameters the normalized width depends on."""

    def norm_width(self, patch: ParamPatch[Self]) -> float|None:
        return self.eval_expr('norm_width',patch=patch)


#PS=TypeVar("PS",bound='XtorParamSchema',covariant=True)
#class XtorParamPatch(ParamPatch,Generic[PS]):
#    param_schema: XtorParamSchema
#    def norm_width(self): return self.param_schema.norm_width(self)

class TestBench[R: Result]:
    registry: ClassVar[dict[str, type[TestBench]]] = {}
    """All defined TestBench subclasses, keyed by '<module>.<qualname>'."""

    resultant: ClassVar[type[Result]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        TestBench.registry[cls.registry_key()] = cls

    @classmethod
    def registry_key(cls) -> str:
        return f"{cls.__module__}.{cls.__qualname__}"

    @staticmethod
    def lookup(key: str) -> type[TestBench]:
        """Find a TestBench class by registry key, importing its module if needed."""
        if key not in TestBench.registry:
            import importlib
            parts = key.split('.')
            # The module is the longest importable prefix (qualname may itself contain dots)
            for i in range(len(parts) - 1, 0, -1):
                modname = '.'.join(parts[:i])
                try:
                    importlib.import_module(modname)
                    break
                except ModuleNotFoundError as e:
                    if e.name is None or not modname.startswith(e.name): raise
        try:
            return TestBench.registry[key]
        except KeyError:
            raise KeyError(f"No TestBench class registered as {key!r}") from None

    def __init__(self, name:str, embedding: Embedding=NilEmbedding()):
        self.name:str = name
        self.embedding = embedding

    def with_DUT(self:TestBench[R], dut: DUT) -> ConnectedTestBench[TestBench[R]]:
        return ConnectedTestBench(self, dut)

    @classmethod
    def like_data(cls, data: BenchData, *args, **kwargs) -> Self:
        raise NotImplementedError("TestBench subclasses must implement like_data()")
    
    def get_simulation(self, dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        raise NotImplementedError("TestBench must implement get_simulation()")

    def process_raw_simulation_result(self, raw_result: RawResult, dut: DUT) -> R:
        raise NotImplementedError("TestBench must implement process_raw_simulation_result()")

    def get_repeater(self:TestBench[R], dut: DUT, model: Model, override_mparams: ParamPatchLike = {}) -> Repeater[TestBench[R]]:
        return self.with_DUT(dut).get_repeater(model, override_mparams=override_mparams)
    
    def run_isolated_sim(self, dut: DUT, model: Model, override_mparams: ParamPatchLike = {}) -> R:
        return self.with_DUT(dut).run_isolated_sim(model, override_mparams=override_mparams)

    def empty_result(self) -> R:
        """A result with the structure this testbench produces (keys, sweep values, metadata),
        but all-NaN data: e.g. a template for PlotUpdaterMPL before anything has run."""
        raise NotImplementedError(f"{type(self).__name__} must implement empty_result()")

    PLOT_NAMES: ClassVar[tuple[str, ...]] = ()
    """The plots this testbench can draw, one axes each, in default order."""

    @classmethod
    def quickplot_mpl(cls, result_main: R|None, result_ref: R|None = None,
                      plot_names: Sequence[str]|None = None, **opts) -> PlotUpdaterMPL:
        """Plot results in a new figure, one axes per plot, side by side.

        Args:
            plot_names: Any subset of PLOT_NAMES, in the order to draw them; None for all.
            opts: Plot options, as the testbench's plot_mpl_series() takes.
        Returns:
            The updater, through which the plots can be updated with new results.
        """
        from compyct.definitions.plotting import PlotUpdaterMPL
        if not cls.PLOT_NAMES:
            raise NotImplementedError(f"{cls.__name__} has no PLOT_NAMES to quickplot")
        template = result_ref if result_ref is not None else result_main
        if template is None:
            raise ValueError("At least one of result_main or result_ref must be provided")
        import matplotlib.pyplot as plt
        plot_names = list(cls.PLOT_NAMES if plot_names is None else plot_names)
        if not plot_names:
            raise ValueError("No plot names given")
        fig, axs = plt.subplots(1, len(plot_names), figsize=(4.5*len(plot_names), 4), squeeze=False)
        updater = PlotUpdaterMPL(cls, dict(zip(plot_names, axs[0])), template, **opts)
        updater.update(result_main=result_main, result_ref=result_ref)
        fig.tight_layout()
        return updater

    @classmethod
    def plot_mpl_setup_axes(cls, axes: Mapping[str, Axes], template: R, **opts) -> None:
        """Set up the given axes (keyed by plot names from PLOT_NAMES), drawing no data: labels,
        scales, titles, grids.  Turn autoscaling off for an axes whose limits must stay fixed.

        Gets the same plot options as plot_mpl_series()."""
        raise NotImplementedError(f"{cls.__name__} must implement plot_mpl_setup_axes()")

    @classmethod
    def plot_mpl_series(cls, result: R, **opts) -> Iterable[PlotSeries]:
        """The curves to plot for a result, for every plot in PLOT_NAMES.

        Each curve's (plot, key) must identify it across results of the same structure, so
        that plots can be updated in place.  Subclasses list the plot options they take."""
        raise NotImplementedError(f"{cls.__name__} must implement plot_mpl_series()")

class _ResultHeader(msgspec.Struct):
    """Just enough of a serialized Result to find out which class to decode it as."""
    testbench: str

class Result(msgspec.Struct, kw_only=True):
    """Processed output of a TestBench simulation.

    Subclasses declare their fields with accurate annotations; arrays should be
    annotated with the NDArray types from compyct.util.serialize so that JSON
    decoding can rebuild them (and so numpy isn't imported to define them).
    """
    data: Any
    testbench: str
    """Registry key of the TestBench class that produced this result (see TestBench.registry)."""
    schema_version: int = 1

    @property
    def testbench_class(self) -> type[TestBench[Self]]:
        return TestBench.lookup(self.testbench)

    def to_bytes(self, fmt: Format = "msgpack") -> bytes:
        """Serialize: "msgpack" is fast and bit-exact, "json" is human-readable (see compyct.util.serialize)."""
        from compyct.util.serialize import encode
        return encode(self, fmt)

    @classmethod
    def from_bytes(cls, buf: bytes, fmt: Format = "msgpack") -> Self:
        """Deserialize, as the Result subclass belonging to the stored testbench.

        Called on a subclass, also checks that the stored result is of that subclass.
        """
        from compyct.util.serialize import decode
        tbclass = TestBench.lookup(decode(buf, _ResultHeader, fmt).testbench)
        rclass = tbclass.resultant
        if not issubclass(rclass, cls):
            raise TypeError(f"Stored result is a {rclass.__qualname__}, not a {cls.__qualname__}")
        return decode(buf, rclass, fmt)

    def save(self, path: str | PathLike, fmt: Format | None = None) -> None:
        """Save to a file, with format inferred from the suffix (.msgpack/.mpk or .json) if not given."""
        from compyct.util.serialize import format_from_path
        Path(path).write_bytes(self.to_bytes(fmt or format_from_path(path)))

    @classmethod
    def load(cls, path: str | PathLike, fmt: Format | None = None) -> Self:
        """Load a file written by save(); see from_bytes()."""
        from compyct.util.serialize import format_from_path
        return cls.from_bytes(Path(path).read_bytes(), fmt or format_from_path(path))

    def quickplot_mpl(self, main: Self|None = None, ref: Self|None = None, **kwargs) -> PlotUpdaterMPL:
        """Plot the result using matplotlib.
        
        Shortcut for self.testbench_class.quickplot_mpl() 
        
        By default, uses self as the "main" plot result, but if main is provided and ref is not,
        self will be used for "ref" plot content instead.  Additional keyword arguments are passed to
        quickplot_mpl(), so if kwarg hints are desired, use the self.testbench_class.quickplot_mpl()
        """
        if main is None: main = self
        elif ref is None: ref = self
        return self.testbench_class.quickplot_mpl(result_main=main, result_ref=ref, **kwargs)

class TestBenchTemplate[TB: TestBench = TestBench]:
    def __init__(self, tbclass:type[TB], *args, **kwargs):
        self.tbclass = tbclass
        self.args = args
        self.kwargs = kwargs
    def bind[R:Result=Result](self: TestBenchTemplate[TestBench[R]], data: BenchData) -> ConnectedTestBench[TestBench[R]]:
        return self.tbclass.like_data(data, *self.args, **self.kwargs).with_DUT(data.dut)

class ConnectedTestBench[TB: TestBench = TestBench]:
    def __init__(self, testbench: TB, dut: DUT):
        self.testbench: Final = testbench
        self.dut = dut

    def get_simulation(self, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        return self.testbench.get_simulation(self.dut, model, override_mparams=override_mparams)

    def process_raw_simulation_result[R:Result](self: ConnectedTestBench[TestBench[R]], raw_result: RawResult) -> R:
        return self.testbench.process_raw_simulation_result(raw_result, dut=self.dut)

    def get_repeater[R:Result=Result](self: ConnectedTestBench[TestBench[R]], model: Model, override_mparams: ParamPatchLike = {}) -> Repeater[TestBench[R]]:
        from compyct.simulation.repeater import Repeater
        simulation, alts = self.get_simulation(model, override_mparams=override_mparams)
        return Repeater.get_repeater(self, simulation, alts)

    def run_isolated_sim[R:Result](self: ConnectedTestBench[TestBench[R]], model: Model, override_mparams: ParamPatchLike = {}) -> R:
        simulation, alts = self.get_simulation(model, override_mparams=override_mparams)

        # Current vacask-bin doesn't have the latest functionality needed
        #return self.process_raw_simulation_result(
        #    simulation.simulator.run_analyses(simulation))

        # So we'll just re-use the repeater to run the analyses
        repeater = self.get_repeater(model, override_mparams=override_mparams)
        return repeater.run_analyses()

    def as_view[R:Result](self: ConnectedTestBench[TestBench[R]],
                          plot_kwargs_by_name: dict[str, dict[str,Any]]|None=None)\
                            -> ConnectedTestBenchView[TestBench[R]]:
        return ConnectedTestBenchView(self, plot_kwargs_by_name=plot_kwargs_by_name)

class ConnectedTestBenchView[TB: TestBench = TestBench]:
    def __init__(self, connected_testbench: ConnectedTestBench[TB],
                 plot_kwargs_by_name: dict[str, dict[str,Any]]|None=None):
        self.ctb = connected_testbench
        self.plot_kwargs_by_name = plot_kwargs_by_name
    def get_repeater[R:Result=Result](self: ConnectedTestBenchView[TestBench[R]], model: Model, override_mparams: ParamPatchLike = {}) -> Repeater[TestBench[R]]:
        from compyct.simulation.repeater import Repeater
        return self.ctb.get_repeater(model, override_mparams=override_mparams)

type ConnectedTestBenchViewLike[TB: TestBench] = ConnectedTestBench[TB]|ConnectedTestBenchView[TB]