
from compyct.definitions.sweep import Sweep1D, ZeroSweepPlan
from compyct.definitions.testbench import Result
from typing import TYPE_CHECKING, ClassVar, Mapping
from compyct.util.numbers import DEFAULT_TEMP_C
from compyct.definitions.testbench import NilEmbedding, TestBench
from compyct.util.serialize import NDArrayComplex, NDArrayFloat  # noqa: TC001 -- needed at runtime, see compyct.util.serialize
if TYPE_CHECKING:
    from compyct.definitions.sweep import Sweep1DLike, SweepPlan
    from compyct.definitions.testbench import DUT, Embedding, Model, XtorDUT
    from compyct.definitions.testbench import AlterableStructure, RawResult
    from compyct.definitions.param_schema import ParamPatchLike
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

class IDriveConstraint:
    def __init__(self, vmin:float, vmax:float, **kwargs):
        """Initialize an IDriveConstraint.

        For example,
        >> `IDriveConstraint(0.0, 1.0, d=0.5)`
        means that the bias voltage should be between 0.0 V and 1.0 V,
        as needed to force a current of 0.5 A at terminal d.
        """
        self.vmin = vmin
        self.vmax = vmax
        assert len(kwargs)==1, "Exactly one terminal must be specified for the IDriveConstraint"
        for terminal, value in kwargs.items():
            self.terminal = terminal
            self.value = value
    def push_out(self, netmap: Mapping[str, str]):
        return type(self)(self.vmin, self.vmax,
              **{netmap.get(self.terminal,self.terminal): self.value})


class SParTB(TestBench[SParResult]):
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

    @staticmethod
    def _wrap_in_bias_tees(circuit: Circuit, dc_netmap: dict[str,str], rf_netmap: dict[str,str]):
        """Adds any needed bias tees to the circuit for the given DC and RF netmaps.

        A bias tee is needed if the DC and RF nets for a terminal are different.
        
        The tees are manually switched (bias_tee3): get_simulation solves the operating point
        with them in DC mode, then switches them to small-signal mode for the S-parameters.

        Returns:
            - the netmap (what the DUT should connect to)
            - the names of the bias tees added
            - the DC input nets for each DUT terminal
        """
        from compyct.testbenches.bench_components import get_bias_tee_model
        updated_netmap={}
        tees=[]
        dc_for_each={}
        for term in dict.fromkeys([*dc_netmap,*rf_netmap]):
            dc_term = dc_netmap.get(term, f'{term}_dc')
            rf_term = rf_netmap.get(term, f'{term}_rf')
            if dc_term == rf_term: updated_netmap[term] = dc_term
            else:
                get_bias_tee_model(which=3).add_to_circuit(
                    circuit=circuit, iparams={}, name=f'{term}_tee',
                    netmap={'dc': dc_term, 'rf': rf_term, 'rfdc': f'{term}_rfdc'})
                updated_netmap[term] = f'{term}_rfdc'
                tees.append(f'{term}_tee')
            dc_for_each[term] = dc_term
        return updated_netmap, tees, dc_for_each

    @staticmethod  
    def _apply_bias_constraints(circuit: Circuit,
                                bias_constraints: Mapping[str, IDriveConstraint],
                                netmap: Mapping[str, str]):
        for vnet, constraint in bias_constraints.items():
            from compyct.testbenches.bench_components import get_idrive_vbiaser_model
            get_idrive_vbiaser_model().add_to_circuit(
                circuit=circuit, name=f'idrive_vbiaser_{vnet}',
                iparams={'idrive': constraint.value, 'vmin': constraint.vmin, 'vmax': constraint.vmax},
                netmap={'vp': vnet, 'vn': netmap[vnet],
                        'cn': constraint.terminal, 'cp': netmap[constraint.terminal]}
            )
        return {constraint.terminal: f'aux_{constraint.terminal}'
                for constraint in bias_constraints.values()}


    def get_simulation(self, dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        circuit = new_circuit(self.name)
        ports, biases = self.ports, self.biases
        biases = {k: v for k, v in self.biases.items() if k!=self.gnd_at}

        rf_netmap={}; dc_netmap={};
        for portno,(portp,portm) in enumerate(ports,start=1):
            if portp not in rf_netmap: rf_netmap[portp]=f'port{portno}p'
            if portm not in rf_netmap: rf_netmap[portm]=f'port{portno}m'
            circuit.V('port'+str(portno), f'port{portno}l', rf_netmap[portm], 0)
            circuit.R('port'+str(portno), f'port{portno}l', rf_netmap[portp], self.Z0)

        dc_netmap = {biasterm:(f'aux_{biasterm}' if v_or_net!='gnd' else str(circuit.gnd))
                     for biasterm, v_or_net in biases.items()}
        netmap, tees, dc_for_each = self._wrap_in_bias_tees(circuit,
               dc_netmap=rf_netmap|dc_netmap, rf_netmap=dc_netmap|rf_netmap)
        self._apply_bias_constraints(circuit,netmap=dc_netmap,
            bias_constraints={k: v.push_out(dc_for_each) for k, v in biases.items()
                                                 if isinstance(v, IDriveConstraint)})

        for biasterm, v_or_net in biases.items():
            if isinstance(v_or_net, IDriveConstraint): continue
            if v_or_net != 'gnd':
                if isinstance(v_or_net, str): 
                    circuit.V(v_or_net, dc_for_each[biasterm], circuit.gnd,0)
                else:
                    circuit.V('aux_'+biasterm, dc_for_each[biasterm], circuit.gnd, v_or_net)

        alts = self.embedding.add_to_circuit(circuit,netmap,dut,model,override_mparams=override_mparams)

        if self.gnd_at is not None:
            circuit.node('0').merge(circuit.node(netmap.get(self.gnd_at,self.gnd_at)))
        simulation = simulation_from_circuit(circuit, temp_C=self.temp_C)

        spar_ports = [(f'Vport{portno}', f'Rport{portno}') for portno in range(1, len(ports)+1)]
        freqs = self.freq_sweep.to_numpy()
        # Per bias point: solve the operating point with the tees in DC mode (warm-started from the
        # previous bias point), then switch the tees to small-signal mode and linearize at that
        # stored solution without re-solving it.  The mode=0 alter is repeated every time, so the
        # control block can be re-run (e.g. by a Repeater) after it ended in mode=1.
        for indbias, (outer_val, inner_val) in enumerate(self.sweep_plan.iter_values()):
            if tees: simulation.alter_instance(*tees, mode=0)
            if self.sweep_plan.outer:
                simulation.alter_instance(f"v{self.sweep_plan.outer}", dc=outer_val)
            if self.sweep_plan.inner:
                simulation.alter_instance(f"v{self.sweep_plan.inner}", dc=inner_val)
            simulation.operating_point(run=False, analysis_name=f'op{indbias}',
                                       store='dcop', nodeset=('dcop' if indbias>0 else None))
            if tees: simulation.alter_instance(*tees, mode=1)
            simulation.spar(spar_ports, frequencies=freqs, run=False, analysis_name=f'sp{indbias}',
                            nodeset='dcop', opsolve=0)
        #for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
        #    if not isinstance(sweep,LinSweep1D):
        #        raise NotImplementedError(f"{self.name} currently only implemented for linear sweeps")
        #    simulation.alter_instance(f"v{self.outer}",dc=outer_val)
        #    simulation.dc(**{f'v{self.inner}':sweep.to_slice()}, run=False, analysis_name=f'dcswp{isweep}')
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
        super().__init__(name=name,freq_sweep=freq_sweep,bias_sweep_plan=sweep_plan,
                         ports=ports,biases=biases,temp_C=temp_C,Z0=Z0,gnd_at=gnd_at)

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