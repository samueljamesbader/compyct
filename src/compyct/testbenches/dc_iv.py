from typing import TYPE_CHECKING, Callable, ClassVar, Final, Optional

from compyct.definitions.testbench import TestBench, DUT, Model, XtorDUT
from compyct.definitions.sweep import SweepPlan, LinSweep1D, SweepPlan
from compyct.definitions.testbench import Result
from compyct.util.serialize import NDArrayFloat  # noqa: TC001 -- needed at runtime, see compyct.util.serialize
from compyct.util.numbers import DEFAULT_TEMP_C

if TYPE_CHECKING:
    from typing import Mapping
    from compyct.util.inspice_util import Circuit, Simulation
    from compyct.definitions.testbench import AlterableStructure, RawResult
    from compyct.definitions.param_schema import ParamPatchLike
    from InSpice.Probe.WaveForm import Analysis

class DCSweepTBResult(Result, kw_only=True):
    data: dict[float, dict[str, NDArrayFloat]]
    name: str
    sign: int
    inner: str
    outer: str
    temp_C: float

class DCSweepTB(TestBench[DCSweepTBResult]):
    inner: str
    outer: str

    def __init__(self, name:str, sweep_plan: SweepPlan,
                    biases: Mapping[str, str|float], sign: int,
                    temp_C: float = DEFAULT_TEMP_C):
        super().__init__(name)
        self.temp_C = temp_C
        #if (sweep_plan.inner and sweep_plan.inner!=self.inner):
        #    raise ValueError(f"Inner sweep must be {self.inner} for {self.name} testbench.")
        self._sweep_plan = sweep_plan
        if not (self.inner in biases.values() and self.outer in biases.values()):
            raise ValueError("Biases must map at least one terminal"
                             " to each of '{self.inner}' and '{self.outer}'.")
        self._biases = biases
        self._sign = sign

    def get_simulation(self, dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        circuit = new_circuit(self.name)
        netmap={}
        for term, voltage_or_net in self._biases.items():
            if isinstance(voltage_or_net, (int, float)):
                circuit.V('aux_'+term, 'auxnet_'+term, circuit.gnd, voltage_or_net)
                netmap[term] = 'auxnet_'+term
            elif voltage_or_net in (self.inner, self.outer):
                circuit.V(voltage_or_net, voltage_or_net, circuit.gnd, 0)
                netmap[term] = voltage_or_net
            elif voltage_or_net == 'gnd': 
                netmap[term] = circuit.gnd
            else:
                raise ValueError(f"Unsupported voltage_or_net value: {voltage_or_net}")

        alts=self.embedding.add_to_circuit(circuit, netmap, dut, model, override_mparams=override_mparams)

        simulation = simulation_from_circuit(circuit, temp_C=self.temp_C)
        for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
            if not isinstance(sweep,LinSweep1D):
                raise NotImplementedError(f"{self.name} currently only implemented for linear sweeps")
            simulation.alter_instance(f"v{self.outer}",dc=outer_val)
            simulation.dc(**{f'v{self.inner}':sweep.to_slice()}, run=False, analysis_name=f'dcswp{isweep}')
        return simulation, alts
    
    resultant: ClassVar[type[DCSweepTBResult]] = DCSweepTBResult
    def process_raw_simulation_result(self, raw_result: RawResult, dut: XtorDUT) -> DCSweepTBResult:
        import numpy as np
        W = dut.norm_width()
        s='-' if self._sign<0 else ''

        result={}
        for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
            result[float(outer_val)]=swdict={}  # float(): numpy scalars aren't serializable
            for trm in (self.inner, self.outer):
                swdict[f'{s}I_{trm[0].upper()} [A]'] = - self._sign*np.asarray(getattr(raw_result[f'dcswp{isweep}'],f'V{trm}'))
                swdict[f'V_{trm[0].upper()} [V]'] =  np.asarray(getattr(raw_result[f'dcswp{isweep}'],f'{trm}'))
                if W is not None:
                    swdict[f'{s}I_{trm[0].upper()}/W [A/m]'] = swdict[f'{s}I_{trm[0].upper()} [A]'] / W
        return self.resultant(data=result, testbench=self.registry_key(), name=self.name, sign=self._sign, inner=self.inner, outer=self.outer,
                             temp_C=float(self.temp_C))

    @classmethod
    def quickplot_mpl(cls, result_main: DCSweepTBResult|None,
                      result_ref: DCSweepTBResult|None = None,
                      yscale: str='linear', ax=None, normalize_y=False):
        res = result_ref or result_main
        assert res is not None, "At least one of result_main or result_ref must be provided"

        import numpy as np
        import matplotlib.pyplot as plt
        res_main = result_main.data if result_main is not None else {}
        res_ref = result_ref.data if result_ref is not None else {}

        if ax is None:
            _, ax = plt.subplots()
        s = '-' if res.sign < 0 else ''
        xkey = f'V_{res.inner[0].upper()} [V]'
        ykey = f'{s}I_D/W [A/m]' if normalize_y else f'{s}I_D [A]'
        olabel = f'V_{res.outer[0].upper()}'

        outer_vals = sorted(set(res_main.keys()) | set(res_ref.keys()))
        colors = plt.get_cmap('viridis')(np.linspace(0, .9, max(len(outer_vals), 1)))
        for color, outer_val in zip(colors, outer_vals):
            label = f'{olabel} = {outer_val:g} V'
            if outer_val in res_ref:
                r = res_ref[outer_val]
                y = np.abs(r[ykey]) if yscale == 'log' else r[ykey]
                ax.plot(r[xkey], y, '.', color=color,
                        label=(None if res_main and outer_val in res_main else label))
            if outer_val in res_main:
                r = res_main[outer_val]
                y = np.abs(r[ykey]) if yscale == 'log' else r[ykey]
                ax.plot(r[xkey], y, '-', color=color, label=label)

        ax.set_yscale(yscale)
        ax.set_xlabel(xkey)
        ax.set_ylabel(f'|{ykey}|' if yscale == 'log' else ykey)
        ax.set_title(res.name)
        if outer_vals:
            ax.legend()
        return ax


class DCIdVg(DCSweepTB):
    DEFAULT_MAPPING = {'g':'gate', 'd':'drain', 'b':'gnd', 's':'gnd'}
    inner = 'gate'
    outer = 'drain'

    def __init__(self, name:str, sweep_plan: SweepPlan,
                    biases: Mapping[str, str|float]=DEFAULT_MAPPING, pol='n',
                    temp_C: float = DEFAULT_TEMP_C):
        super().__init__(name=name, sweep_plan=sweep_plan, biases=biases,
                         sign = (-1 if pol=='p' else 1), temp_C=temp_C)
    @classmethod
    def quickplot_mpl(cls,*args,**kwargs):
        return super().quickplot_mpl(*args,**({'yscale': 'log', **kwargs}))

class DCIdVd(DCSweepTB):
    DEFAULT_MAPPING = {'g':'gate', 'd':'drain', 'b':'gnd', 's':'gnd'}
    inner = 'drain'
    outer = 'gate'

    def __init__(self, name:str, sweep_plan: SweepPlan, 
                    biases: Mapping[str, str|float]=DEFAULT_MAPPING, pol='n',
                    temp_C: float = DEFAULT_TEMP_C):
        super().__init__(name=name, sweep_plan=sweep_plan, biases=biases,
                         sign = (-1 if pol=='p' else 1), temp_C=temp_C)

    @classmethod
    def quickplot_mpl(cls,*args,**kwargs):
        return super().quickplot_mpl(*args,**({'yscale': 'linear', **kwargs}))


if __name__ == '__main__':
    #import logging
    #logging.basicConfig(level=logging.WARNING)
    #logging.getLogger('compyct').setLevel(logging.INFO)
    from dotenv import load_dotenv; load_dotenv()
    from importlib import resources
    from compyct.model.vamodel import XtorVaModel
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.testbench import PDUT, XtorDUT
    from compyct.definitions.testbench import XtorParamSchema
    from compyct.definitions.param_schema import ParamPatch
    from typing import Self

    txmod = get_trivial_xtor_model()
    dut=XtorDUT({'l':2e-6},ref=txmod)

    #txmod = VaModel('txtor','trivial_xtor',vafile=vapath,term_order=['d','g','s','b'],prefix='M',param_schema=txps)

    
    dcidvg=DCIdVg("IdVg",RectangularSweepPlan(slice(0, 1,.1),[.05,1]))
    result=dcidvg.run_isolated_sim(dut, txmod)
    result.quickplot_mpl(normalize_y=True)

    dcidvd=DCIdVd("IdVd",RectangularSweepPlan(slice(0,1,.1),[0,.2,.4,.6,.8,1]))
    repeater=dcidvd.get_repeater(dut,txmod)
    print(repeater.simulation)
    result=repeater.run_analyses()
    result.quickplot_mpl(normalize_y=True)

    #repeater.alter_addressed(u0=.5) # model param
    repeater.alter_addressed(l=50e-6) # instance parameter

    result=repeater.run_analyses()
    result.quickplot_mpl(normalize_y=True)

    result=dcidvd.run_isolated_sim(dut, txmod)
    result.quickplot_mpl(normalize_y=True)

    import matplotlib.pyplot as plt; plt.show()