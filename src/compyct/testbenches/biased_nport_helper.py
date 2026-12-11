"""Shared machinery for testbenches that bias an N-port DUT and measure it through RF ports:
bias tees, voltage biases, and current biases (IDriveConstraint, via idrive_vbiaser servos)."""
from typing import TYPE_CHECKING, Callable, Collection, Mapping

if TYPE_CHECKING:
    from compyct.definitions.sweep import SweepPlan
    from compyct.definitions.testbench import DUT, Embedding, Model
    from compyct.definitions.testbench import AlterableStructure
    from compyct.definitions.param_schema import ParamPatchLike
    from compyct.util.inspice_util import Circuit, Simulation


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

#def biased_nport_get_simulation_helper(name:str,
#        embedding: Embedding, ports: list[tuple[str, str]], gnd_at: str,
#        biases: dict[str, float|str|IDriveConstraint], sweep_plan: SweepPlan,
#        dut: DUT, model: Model, port_func: Callable[[Circuit, int,str,str], None],
#        override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
class BiasedNPortMixin:
    name: str
    ports: tuple[tuple[str,str], tuple[str,str]]
    gnd_at: str|None
    biases: Mapping[str, str|float|IDriveConstraint]
    sweep_plan: SweepPlan
    port_func: Callable[[Circuit, int, str, str], None]
    temp_C: float
    embedding: Embedding

    def _idrive_scale(self, dut: DUT) -> tuple[float, Collection[str]]:
        """Factor from IDriveConstraint values (fixed or swept) to the drive current [A], and the
        DUT parameters it depends on, which are locked against altering through a Repeater
        (the drive current would not follow).  Default: currents are absolute."""
        return 1.0, []

    def _iter_bias_values(self):
        """The bias points ``(outer_val, inner_val)``, in simulation order (bias_ind).

        Zigzagged, so each operating point is warm-started from a nearby one, rather than
        jumping from the end of one inner sweep to the start of the next."""
        return self.sweep_plan.iter_values(zigzag=True)

    def _netlisting_helper(self, dut:DUT, model: Model, override_mparams={})\
            -> tuple[Circuit, AlterableStructure, list[str], list[str], dict[str,tuple[str,str,float]] ]:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        circuit = new_circuit(self.name)
        ports, biases = self.ports, self.biases
        biases = {k: v for k, v in biases.items() if k!=self.gnd_at}

        # Create all RF ports
        rf_netmap={}; dc_netmap={};
        for portno,(portp,portm) in enumerate(ports,start=1):
            if portp not in rf_netmap: rf_netmap[portp]=f'port{portno}p'
            if portm not in rf_netmap: rf_netmap[portm]=f'port{portno}m'
            self.port_func(circuit, portno, rf_netmap[portp], rf_netmap[portm])

        # For anything that requires both a separate DC and RF connection,
        # created the bias tees between the ports and DUT, collecting the 
        # netmap the DUT will use, a list of the tees, and the DC input mappings
        dc_netmap = {biasterm:(f'aux_{biasterm}' if v_or_net!='gnd' else str(circuit.gnd))
                     for biasterm, v_or_net in biases.items()}
        netmap, tees, dc_for_each = self._wrap_in_bias_tees(circuit,
           dc_netmap=rf_netmap|dc_netmap, rf_netmap=dc_netmap|rf_netmap)
        del dc_netmap, rf_netmap

        # How to set each named sweep: (instance, parameter, scale from sweep value to parameter)
        sweep_targets: dict[str, tuple[str, str, float]] = {}
        idrive_scale, idrive_scale_params = self._idrive_scale(dut)

        # Place any the IDriveConstraint-controlled biasers in the circuit
        sensed = self._check_idrive_constraints(biases)
        servos: list[str] = []
        for biasterm, c in biases.items():
            if not isinstance(c, IDriveConstraint): continue
            from compyct.testbenches.bench_components import get_idrive_vbiaser_model
            get_idrive_vbiaser_model().add_to_circuit(circuit=circuit, name=(vbname:=f'idrive_{biasterm}'),
                iparams={'idrive': (0.0 if isinstance(c.value, str) else c.value*idrive_scale),
                         'vmin': c.vmin, 'vmax': c.vmax},
                netmap={'vp': dc_for_each[biasterm], 'vn': str(circuit.gnd),
                        'cp': dc_for_each[c.terminal]+"_isense", 'cn': dc_for_each[c.terminal]})
            # Push the dc input node through the sense branch of the idrive_vbiaser
            dc_for_each[c.terminal] = dc_for_each[c.terminal]+"_isense"
            if isinstance(c.value, str):
                sweep_targets[c.value] = (vbname, 'idrive', idrive_scale)
            servos.append(vbname)

        # Add voltage sources for each voltage bias
        for biasterm, v_or_net in biases.items():
            if isinstance(v_or_net, IDriveConstraint) or v_or_net == 'gnd': continue
            if isinstance(v_or_net, str):
                circuit.V(v_or_net, dc_for_each[biasterm], circuit.gnd, 0)
                sweep_targets[v_or_net] = (f'v{v_or_net}', 'dc', 1.0)
            else:
                circuit.V('aux_'+biasterm, dc_for_each[biasterm], circuit.gnd, v_or_net)

        # Add the DUT itself
        alts = self.embedding.add_to_circuit(circuit,netmap,dut,model,override_mparams=override_mparams)
        if servos and idrive_scale_params:
            alts = alts.with_locked(idrive_scale_params,
                f"{self.name}'s drive currents are scaled by a DUT quantity depending on "
                f"{list(idrive_scale_params)}, so these can't be altered without rebuilding the simulation")

        # Ensure a ground connection
        if self.gnd_at is not None:
            circuit.node('0').merge(circuit.node(netmap.get(self.gnd_at,self.gnd_at)))

        return circuit, alts, tees, servos, sweep_targets

    def _simulation_helper(self, circuit: Circuit, tees: list[str], servos: list[str],
                         sweep_targets: dict[str, tuple[str,str,float]],
                         analysis_func: Callable[[Simulation,int,str,int], None]) -> Simulation:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        simulation = simulation_from_circuit(circuit, temp_C=self.temp_C)
        
        # Check the sweep plan against the available sweep targets
        for swname in (self.sweep_plan.outer, self.sweep_plan.inner):
            if swname is not None and swname not in sweep_targets:
                raise ValueError(f"Sweep {swname!r} is not a bias of {self.name}: {list(sweep_targets)}")

        # Per bias point: solve the operating point with the bias tees and idrive_vbiasers in DC
        # mode (warm-started from the previous bias point), then switch them to small-signal mode
        # and linearize at that stored solution without re-solving it.  The mode=0 alter is
        # repeated every time, so the control block can be re-run (e.g. by a Repeater) after it
        # ended in mode=1.
        # And for the operating point at first bias, start the idrive_vbiasers' servos in held mode
        # (same as small-signal mode), do a solve there before switching the servos on.  Otherwise
        # the device generally has no transconductance initially, which makes the servo singular.
        switched = tees + servos
        for bias_ind, (outer_val, inner_val) in enumerate(self._iter_bias_values()):
            if switched: simulation.alter_instance(*switched, mode=0)
            for swname, swval in ((self.sweep_plan.outer, outer_val), (self.sweep_plan.inner, inner_val)):
                if swname is not None:
                    inst, param, scale = sweep_targets[swname]
                    simulation.alter_instance(inst, **{param: swval*scale})
            if bias_ind == 0 and servos:
                simulation.alter_instance(*servos, mode=1)
                simulation.operating_point(run=False, analysis_name='op_servo_start', store='dcop')
                simulation.alter_instance(*servos, mode=0)
            simulation.operating_point(run=False, analysis_name=f'op{bias_ind}', store='dcop',
                    nodeset=('dcop' if (bias_ind>0 or servos) else None))
            if switched: simulation.alter_instance(*switched, mode=1)
            analysis_func(simulation, bias_ind, 'dcop', 0)
        return simulation
    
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
    def _check_idrive_constraints(biases: Mapping[str, str|float|IDriveConstraint]):
        """Each IDriveConstraint must set the current of a distinct terminal with a voltage bias."""
        sensed = [c.terminal for c in biases.values() if isinstance(c, IDriveConstraint)]
        if len(set(sensed)) != len(sensed):
            raise ValueError(f"Multiple IDriveConstraints on the same terminal: {sensed}")
        for t in sensed:
            if isinstance(biases.get(t), IDriveConstraint) or biases.get(t, 'gnd') == 'gnd':
                raise ValueError(f"IDriveConstraint sets the current of terminal {t!r}, "
                                 f"which must have a (non-gnd) voltage bias, not {biases.get(t, 'gnd')!r}")
        return set(sensed)
