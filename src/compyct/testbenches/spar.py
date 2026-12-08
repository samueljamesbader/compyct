
from compyct.definitions.sweep import Sweep1D, ZeroSweepPlan
from compyct.definitions.testbench import Result
from typing import TYPE_CHECKING, Mapping
from compyct.util.numbers import DEFAULT_TEMP_C
from compyct.definitions.testbench import TestBench
if TYPE_CHECKING:
    from compyct.util.serialize import NDArrayFloat
    from compyct.definitions.sweep import SweepPlan
    from compyct.definitions.testbench import DUT, Model, XtorDUT
    from compyct.definitions.testbench import AlterableStructure, RawResult
    from compyct.definitions.param_schema import ParamPatchLike
    from compyct.util.inspice_util import Circuit, Simulation


class SParResult(Result, kw_only=True):
    data: dict[tuple[float,float], dict[str, NDArrayFloat]]
    name: str
    outer: str
    inner: str
    temp_C: float
    Z0: float

class SParTB(TestBench[SParResult]):
    def __init__(self, name:str, freq_sweep: Sweep1D,
                    ports: tuple[tuple[str,str], tuple[str,str]],
                    biases: Mapping[str|tuple[str,str]|tuple[str,str,str,str], str|float],
                    bias_sweep_plan: SweepPlan = ZeroSweepPlan(),
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        super().__init__(name)
        self.sweep_plan = bias_sweep_plan
        self.temp_C = temp_C
        self.ports = ports
        self.biases = biases
        self.Z0 = Z0

    def get_simulation(self, dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        circuit = new_circuit(self.name)
        ports, biases = self.ports, self.biases
        netmap={}
        for portno,(portp,portm) in enumerate(ports,start=1):
            if (portp,portm) in biases:
                from compyct.testbenches.bench_components import get_bias_tee_model
                get_bias_tee_model(which=1).add_to_circuit(circuit=circuit, iparams={}, netmap={
                    'dc':f'auxnet_port{portno}dc','rf':f'port{portno}rf','rfdc':f'port{portno}'}, name=f'port{portno}_tee')
                connect_port_to=f'port{portno}rf'
            else: connect_port_to=f'port{portno}p'
            circuit.V('port'+str(portno), f'port{portno}l', f'port{portno}m', 0)
            circuit.R('port'+str(portno), f'port{portno}l', connect_port_to, self.Z0)
            netmap[portp], netmap[portm] = f'port{portno}p', f'port{portno}m'
        for biasterm, v_or_net in biases.items():
            if isinstance(biasterm, tuple):
                if biasterm not in ports:
                    raise ValueError(f"Differential biases must be ports: {biasterm}")
                else:
                    biasp,biasm,todev =\
                        f'port{ports.index(biasterm)+1}dc',f'port{ports.index(biasterm)+1}m',False
            else: biasp,biasm,todev = biasterm, 'gnd', True
            if v_or_net == 'gnd': netmap[biasp] = circuit.gnd
            else:
                v_or_net = v_or_net if isinstance(v_or_net, (int, float)) else 0
                circuit.V('aux_'+biasp, 'auxnet_'+biasp, biasm, v_or_net)
                if todev: netmap[biasp] = 'auxnet_'+biasp

        #print(netmap)
        #print(circuit)
        alts = self.embedding.add_to_circuit(circuit,netmap,dut,model,override_mparams=override_mparams)

        # Ensure the circuit has a ground node by merging 'port1m' with '0' if necessary
        if not circuit.has_ground_node():
            circuit.node('0').merge(circuit.node('port1m'))
        simulation = simulation_from_circuit(circuit, temp_C=self.temp_C)

        for indbias, (outer_val, inner_val) in enumerate(self.sweep_plan.iter_values()):
            if self.sweep_plan.outer:
                simulation.alter_instance(f"v{self.sweep_plan.outer}", dc=outer_val)
            if self.sweep_plan.inner:
                simulation.alter_instance(f"v{self.sweep_plan.inner}", dc=inner_val)
            simulation.dc(run=False,analysis_name=f'op{indbias}',store='op',write=0)
            simulation.spar(run=False,analysis_name=f'sp{indbias}',nodeset='op',opsolve=0)
        #for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
        #    if not isinstance(sweep,LinSweep1D):
        #        raise NotImplementedError(f"{self.name} currently only implemented for linear sweeps")
        #    simulation.alter_instance(f"v{self.outer}",dc=outer_val)
        #    simulation.dc(**{f'v{self.inner}':sweep.to_slice()}, run=False, analysis_name=f'dcswp{isweep}')
        return simulation, alts

class XtorSParTB(SParTB):
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_BIASES = {('g','s'):'gate', ('d','s'):'drain', 's':'gnd','b':'gnd'}
    def __init__(self, name:str,
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    biases: Mapping[tuple[str,str]|str, str|float]=DEFAULT_BIASES,
                    sweep_plan: SweepPlan = ZeroSweepPlan(),
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        super().__init__(name=name,bias_sweep_plan=sweep_plan,ports=ports,
            biases=biases,temp_C=temp_C,Z0=Z0)

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()

    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.sweep import SweepPlan
    from compyct.definitions.testbench import PDUT, XtorDUT

    from compyct.examples.lumped_examples import tpad_resistor_attenuator
    tb = SParTB(name="test",freq_sweep=Sweep1D([1e9]), 
                ports=(('a','c'),('b','c')),biases={})
    dut=tpad_resistor_attenuator.get_dut({'A': 2.0})
    print(tb.get_simulation(dut, tpad_resistor_attenuator)[0])


    
    #from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    #txmod = get_trivial_xtor_model()
    #dut=XtorDUT({'l':2e-6},ref=txmod)
    #tb = XtorSParTB(name="test", sweep_plan=SweepPlan(),)
    #print(tb.get_simulation(dut,txmod))