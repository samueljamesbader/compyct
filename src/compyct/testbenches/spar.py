from functools import cached_property

from compyct.definitions.sweep import Sweep1D, ZeroSweepPlan
from compyct.definitions.testbench import Result
from typing import TYPE_CHECKING, ClassVar, Collection, Mapping
from compyct.util.numbers import DEFAULT_TEMP_C
from compyct.definitions.testbench import NilEmbedding, TestBench
from compyct.testbenches.biased_nport_helper import BiasedNPortMixin, IDriveConstraint
from compyct.util.serialize import NDArrayComplex, NDArrayFloat  # noqa: TC001 -- needed at runtime, see compyct.util.serialize
if TYPE_CHECKING:
    from compyct.definitions.sweep import Sweep1DLike, SweepPlan
    from compyct.definitions.testbench import DUT, Embedding, Model, XtorDUT
    from compyct.definitions.testbench import AlterableStructure, RawResult
    from compyct.util.inspice_util import Circuit, Simulation


class SParResult(Result, kw_only=True):
    freq: NDArrayFloat
    """Frequencies [Hz], shared by all bias points."""
    data: dict[tuple[float,float], dict[str, NDArrayComplex]]
    """``{(outer_val, inner_val): {'S11': ..., 'S21': ..., ...}}``, each array indexed by frequency."""
    name: str
    outer: str|None
    inner: str|None
    temp_C: float
    Z0: float
    def to_networks(self):
        import numpy as np
        from skrf import Frequency, Network
        networks = {}
        frequency = Frequency.from_f(self.freq, unit='Hz')
        for (outer_val, inner_val), s_dict in self.data.items():
            # skrf wants s indexed [freq, port_i, port_j]
            s_matrix = np.moveaxis(np.array([[s_dict['S11'], s_dict['S12']],
                                             [s_dict['S21'], s_dict['S22']]]), -1, 0)
            net = Network(frequency=frequency, s=s_matrix, z0=self.Z0)
            networks[(outer_val, inner_val)] = net
        return networks


class SParTB(TestBench[SParResult],BiasedNPortMixin):
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]],
                    biases: Mapping[str, str|float|IDriveConstraint],
                    bias_sweep_plan: SweepPlan = ZeroSweepPlan(), gnd_at:str|None = 'port1m',
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0,
                    embedding: Embedding = NilEmbedding()):
        super().__init__(name, embedding=embedding)
        self.freq_sweep = Sweep1D(freq_sweep)
        self.sweep_plan = bias_sweep_plan
        self.temp_C = temp_C
        self.ports = ports
        self.biases = biases
        self.Z0 = Z0
        self.gnd_at = gnd_at


    @cached_property
    def _freqs(self) -> NDArrayFloat:
        return self.freq_sweep.to_numpy()

    def port_func(self, circuit:Circuit, portno: int, portp: str, portm: str):
        circuit.V('port'+str(portno), f'port{portno}l', portm, 0)
        circuit.R('port'+str(portno), f'port{portno}l', portp, self.Z0)
    def analysis_func(self, simulation: Simulation, bias_ind: int, nodeset: str, opsolve: int):
        spar_ports = [(f'Vport{portno}', f'Rport{portno}') for portno in range(1, len(self.ports)+1)]
        simulation.spar(spar_ports, frequencies=self._freqs, run=False, analysis_name=f'sp{bias_ind}',
                        nodeset=nodeset, opsolve=opsolve)
        
    def get_simulation(self, dut: DUT, model: Model, override_mparams: dict[str,str]={})\
            -> tuple[Simulation, AlterableStructure]:

        circuit, alts, tees, servos, sweep_targets \
            = self._netlisting_helper(dut, model,override_mparams=override_mparams)
        simulation=self._simulation_helper(circuit,tees,servos,sweep_targets,self.analysis_func)
        return simulation, alts

    resultant: ClassVar[type[SParResult]] = SParResult
    def process_raw_simulation_result(self, raw_result: RawResult, dut: DUT) -> SParResult:
        import numpy as np
        from compyct.simulation.spar_monkey import SParAnalysis
        n = len(self.ports)
        data = {}
        freq = self.freq_sweep.to_numpy()
        for indbias, (outer_val, inner_val) in enumerate(self.sweep_plan.iter_values()):
            analysis = raw_result[f'sp{indbias}']
            assert isinstance(analysis, SParAnalysis)
            freq = np.asarray(analysis.frequency, dtype=np.float64)
            # float(): numpy scalars aren't serializable
            data[(float(outer_val), float(inner_val))] = {
                f'S{i+1}{j+1}': analysis.s[:, i, j].copy() for i in range(n) for j in range(n)}
        return self.resultant(freq=freq, data=data, testbench=self.registry_key(), name=self.name,
                              outer=self.sweep_plan.outer, inner=self.sweep_plan.inner,
                              temp_C=float(self.temp_C), Z0=float(self.Z0))


class VDriveXtorSParTB(SParTB):
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_BIASES = {'g':'gate', 'd':'drain', 's':'gnd', 'b':'gnd'}
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    biases: Mapping[str, str|float]=DEFAULT_BIASES,gnd_at: str = DEFAULT_GND,
                    sweep_plan: SweepPlan = ZeroSweepPlan(),
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        if any(k not in biases.values() for k in ('gate', 'drain')):
            raise ValueError("Biases must include 'gate' and 'drain'")
        super().__init__(name=name,freq_sweep=freq_sweep,bias_sweep_plan=sweep_plan,
                         ports=ports,biases=biases,temp_C=temp_C,Z0=Z0,gnd_at=gnd_at)

class XtorIDriveScaleMixin():
    normalized_current: bool = False
    def _idrive_scale(self, dut: XtorDUT) -> tuple[float, Collection[str]]:
        """With normalized_current, currents are per normalized width [A/m]."""
        if not self.normalized_current: return 1.0, []
        w = dut.norm_width()
        if w is None: raise ValueError("normalized_current=True requires a DUT with a norm width defined")
        return w, dut.iparams.param_schema.norm_width_params

class IDriveXtorSParTB(XtorIDriveScaleMixin, SParTB):
    """S-parameters of a transistor biased at a given drain current and drain voltage.

    The gate voltage is solved for (within ``vg_bounds``) so the drain carries the drain current.
    Sweep names are 'drain_current' and 'drain' (voltage); which is inner and which outer is up
    to the sweep plan, though typically the drain voltage is outer.  For a p-type device, give
    negative currents, drain voltages and gate bounds.
    """
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike, vg_bounds: tuple[float, float],
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    gnd_at: str = DEFAULT_GND, sweep_plan: SweepPlan = ZeroSweepPlan(),
                    normalized_current: bool = False,
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        """
        Args:
            vg_bounds: (min, max) gate-source voltage [V].  If the drain current is not reachable
                within these, the operating point fails.
            normalized_current: If True, drain currents are per normalized width [A/m].
        """
        biases = {'g': IDriveConstraint(*vg_bounds, d='drain_current'), 'd': 'drain',
                  's': 'gnd', 'b': 'gnd'}
        self.normalized_current=normalized_current
        super().__init__(name=name, freq_sweep=freq_sweep, bias_sweep_plan=sweep_plan,
                         ports=ports, biases=biases, temp_C=temp_C, Z0=Z0, gnd_at=gnd_at)

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()

    #import logging; logging.basicConfig(level=logging.INFO)

    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.sweep import SweepPlan
    from compyct.definitions.testbench import PDUT, XtorDUT

    from compyct.examples.lumped_examples import tpad_resistor_attenuator
    tb = SParTB(name="test",freq_sweep=Sweep1D([1e9]), 
                ports=(('s1','g'),('s2','g')),biases={'s1':5})
    dut=tpad_resistor_attenuator.get_dut({'A': 2.0})
    #print(tb.get_simulation(dut, tpad_resistor_attenuator)[0])
    #print(tb.run_isolated_sim(dut, tpad_resistor_attenuator))


    
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    txmod = get_trivial_xtor_model()
    dut=XtorDUT({'l':2e-6},ref=txmod)
    tb = VDriveXtorSParTB(name="test", freq_sweep=Sweep1D([1e9]),
                          sweep_plan=RectangularSweepPlan(slice(0,1,.1),[3],names=('gate','drain'),),)
    print(tb.get_simulation(dut,txmod)[0])
    print(tb.run_isolated_sim(dut,txmod))


    # Same transistor biased by drain current instead of gate voltage: the gate voltage is
    # solved for within vg_bounds, at drain currents of 1-100 uA/um (normalized to the width)
    tb = IDriveXtorSParTB(name="test_idrive", freq_sweep=Sweep1D([1e9]), vg_bounds=(-.5, 1.5),
                          sweep_plan=RectangularSweepPlan({'start': 1, 'stop': 100, 'nump': 5}, [.5, 1],
                                                          names=('drain_current', 'drain')),
                          normalized_current=True)
    print(tb.get_simulation(dut,txmod)[0])
    print(tb.run_isolated_sim(dut,txmod))
