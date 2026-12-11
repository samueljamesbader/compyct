
from compyct.definitions.sweep import Sweep1D, ZeroSweepPlan
from compyct.definitions.testbench import Result
from typing import TYPE_CHECKING, ClassVar, Mapping, cast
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
    def __init__(self, vmin:float, vmax:float, **kwargs: float|str):
        """Initialize an IDriveConstraint.

        For example,
        >> `IDriveConstraint(0.0, 1.0, d=0.5)`
        means that the bias voltage should be between 0.0 V and 1.0 V,
        as needed to force a current of 0.5 A into terminal d.
        The current may instead be a sweep name, e.g. `d='drain_current'`.
        """
        self.vmin = vmin
        self.vmax = vmax
        assert len(kwargs)==1, "Exactly one terminal must be specified for the IDriveConstraint"
        for terminal, value in kwargs.items():
            self.terminal = terminal
            self.value = value


class SParTB(TestBench[SParResult]):
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]],
                    biases: Mapping[str, str|float|IDriveConstraint],
                    bias_sweep_plan: SweepPlan = ZeroSweepPlan(), gnd_at:str|None = 'port1m',
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0,
                    embedding: Embedding = NilEmbedding(), normalized_current: bool = False):
        """
        Args:
            normalized_current: If True, IDriveConstraint currents (fixed or swept) are per
                normalized width of the DUT [A/m].  The DUT's width parameters then can't be
                altered through a Repeater, since the drive current would not follow.
        """
        super().__init__(name, embedding=embedding)
        self.freq_sweep = Sweep1D(freq_sweep)
        self.sweep_plan = bias_sweep_plan
        self.temp_C = temp_C
        self.ports = ports
        self.biases = biases
        self.Z0 = Z0
        self.gnd_at = gnd_at
        self.normalized_current = normalized_current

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

    def _current_scale(self, dut: DUT) -> float:
        """Factor from IDriveConstraint values to the drive current [A]."""
        if not self.normalized_current: return 1.0
        if (w := getattr(dut, 'norm_width', lambda: None)()) is None:
            raise ValueError("normalized_current=True requires a DUT with a normalized width")
        return w

    def _check_idrive_constraints(self, biases: Mapping[str, str|float|IDriveConstraint]):
        """Each IDriveConstraint must set the current of a distinct terminal with a voltage bias."""
        sensed = [c.terminal for c in biases.values() if isinstance(c, IDriveConstraint)]
        if len(set(sensed)) != len(sensed):
            raise ValueError(f"Multiple IDriveConstraints on the same terminal: {sensed}")
        for t in sensed:
            if isinstance(biases.get(t), IDriveConstraint) or biases.get(t, 'gnd') == 'gnd':
                raise ValueError(f"IDriveConstraint sets the current of terminal {t!r}, "
                                 f"which must have a (non-gnd) voltage bias, not {biases.get(t, 'gnd')!r}")
        return set(sensed)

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

        # A terminal whose current is set by an IDriveConstraint gets its DC voltage source on an
        # extra node, feeding the terminal through the sense branch of an idrive_vbiaser
        sensed = self._check_idrive_constraints(biases)
        src_node = {t: (f'{dc_for_each[t]}_isense' if t in sensed else dc_for_each[t]) for t in biases}

        # How to set each named sweep: (instance, parameter, scale)
        sweep_targets: dict[str, tuple[str, str, float]] = {}
        for biasterm, v_or_net in biases.items():
            if isinstance(v_or_net, IDriveConstraint) or v_or_net == 'gnd': continue
            if isinstance(v_or_net, str):
                circuit.V(v_or_net, src_node[biasterm], circuit.gnd, 0)
                sweep_targets[v_or_net] = (f'v{v_or_net}', 'dc', 1.0)
            else:
                circuit.V('aux_'+biasterm, src_node[biasterm], circuit.gnd, v_or_net)

        # The idrive_vbiaser sets the voltage of the constrained terminal's DC node
        iscale = self._current_scale(dut)
        servos: list[str] = []
        for biasterm, c in biases.items():
            if not isinstance(c, IDriveConstraint): continue
            from compyct.testbenches.bench_components import get_idrive_vbiaser_model
            get_idrive_vbiaser_model().add_to_circuit(circuit=circuit, name=(vbname:=f'idrive_{biasterm}'),
                iparams={'idrive': (0.0 if isinstance(c.value, str) else c.value*iscale),
                         'vmin': c.vmin, 'vmax': c.vmax},
                netmap={'vp': dc_for_each[biasterm], 'vn': str(circuit.gnd),
                        'cp': src_node[c.terminal], 'cn': dc_for_each[c.terminal]})
            if isinstance(c.value, str):
                sweep_targets[c.value] = (vbname, 'idrive', iscale)
            servos.append(vbname)
        for swname in (self.sweep_plan.outer, self.sweep_plan.inner):
            if swname is not None and swname not in sweep_targets:
                raise ValueError(f"Sweep {swname!r} is not a bias of {self.name}: {list(sweep_targets)}")

        alts = self.embedding.add_to_circuit(circuit,netmap,dut,model,override_mparams=override_mparams)
        if self.normalized_current and sensed:
            schema = cast('XtorDUT', dut).iparams.param_schema
            alts = alts.with_locked(schema.norm_width_params,
                f"{self.name} drives a normalized current, so the DUT width parameters "
                f"{schema.norm_width_params} can't be altered without rebuilding the simulation")

        if self.gnd_at is not None:
            circuit.node('0').merge(circuit.node(netmap.get(self.gnd_at,self.gnd_at)))
        simulation = simulation_from_circuit(circuit, temp_C=self.temp_C)

        spar_ports = [(f'Vport{portno}', f'Rport{portno}') for portno in range(1, len(ports)+1)]
        freqs = self.freq_sweep.to_numpy()
        # Per bias point: solve the operating point with the bias tees and idrive_vbiasers in DC
        # mode (warm-started from the previous bias point), then switch them to small-signal mode
        # and linearize at that stored solution without re-solving it.  The mode=0 alter is
        # repeated every time, so the control block can be re-run (e.g. by a Repeater) after it
        # ended in mode=1.
        # And for the operating point at first bias, start the idrive_vbiasers' servos in held mode
        # (same as small-signal mode), do a solve there before switching the servos on.  Otherwise
        # the device generally has no transconductance initially, which makes the servo singular.
        switched = tees + servos
        for indbias, (outer_val, inner_val) in enumerate(self.sweep_plan.iter_values()):
            if switched: simulation.alter_instance(*switched, mode=0)
            for swname, swval in ((self.sweep_plan.outer, outer_val), (self.sweep_plan.inner, inner_val)):
                if swname is not None:
                    inst, param, scale = sweep_targets[swname]
                    simulation.alter_instance(inst, **{param: swval*scale})
            if indbias == 0 and servos:
                simulation.alter_instance(*servos, mode=1)
                simulation.operating_point(run=False, analysis_name='op_servo_start', store='dcop')
                simulation.alter_instance(*servos, mode=0)
            simulation.operating_point(run=False, analysis_name=f'op{indbias}', store='dcop',
                    nodeset=('dcop' if (indbias>0 or servos) else None))
            if switched: simulation.alter_instance(*switched, mode=1)
            simulation.spar(spar_ports, frequencies=freqs, run=False, analysis_name=f'sp{indbias}',
                            nodeset='dcop', opsolve=0)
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

class IDriveXtorSParTB(SParTB):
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
        super().__init__(name=name, freq_sweep=freq_sweep, bias_sweep_plan=sweep_plan,
                         ports=ports, biases=biases, temp_C=temp_C, Z0=Z0, gnd_at=gnd_at,
                         normalized_current=normalized_current)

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
