
from typing import TYPE_CHECKING, Optional

from compyct.definitions.testbench import TestBench, DUT, Model, XtorDUT
from compyct.util.inspice_util import new_circuit, simulation_from_circuit
from compyct.definitions.sweep import SweepPlan, SingleUniformSweep, SweepPlan

if TYPE_CHECKING:
    from typing import Mapping
    import numpy as np
    from numpy.typing import NDArray
    from InSpice.Probe.WaveForm import Analysis
    from compyct.util.inspice_util import Circuit, Simulation
    type RawResult = dict[str,Analysis]
    type Result = dict[float,dict[str,NDArray[np.float64]]]

class DCSweepTB(TestBench):
    inner: str
    outer: str
    def __init__(self, name:str, sweep_plan: SweepPlan, 
                    biases: Mapping[str, str|float], sign: int):
        super().__init__(name)
        #if (sweep_plan.inner and sweep_plan.inner!=self.inner):
        #    raise ValueError(f"Inner sweep must be {self.inner} for {self.name} testbench.")
        self._sweep_plan = sweep_plan
        if not (self.inner in biases.values() and self.outer in biases.values()):
            raise ValueError("Biases must map at least one terminal"
                             " to each of '{self.inner}' and '{self.outer}'.")
        self._biases = biases
        self._sign = sign

    def get_simulation(self, dut: DUT, model: Model) -> Simulation:
        circuit = new_circuit(self.name)
        netmap={}
        for term, voltage_or_net in self._biases.items():
            if isinstance(voltage_or_net, (int, float)):
                circuit.V('aux_'+term, 'auxnet_'+term, circuit.gnd, voltage_or_net) # type:ignore
                netmap[term] = 'auxnet_'+term
            elif voltage_or_net in (self.inner, self.outer):
                circuit.V(voltage_or_net, voltage_or_net, circuit.gnd, 0) # type:ignore
                netmap[term] = voltage_or_net
            elif voltage_or_net == 'gnd': 
                netmap[term] = circuit.gnd

        self.embedding.add_to_circuit(circuit, netmap, dut, model)

        simulation = simulation_from_circuit(circuit)
        for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
            if not isinstance(sweep,SingleUniformSweep):
                raise NotImplementedError(f"{self.name} currently only implemented for uniform sweeps")
            simulation.alter_instance(f"v{self.outer}",dc=outer_val)
            simulation.dc(**{f'v{self.inner}':sweep.to_slice()}, run=False, analysis_name=f'dcswp{isweep}')
        return simulation
    
    def process_raw_simulation_result(self, raw_result: RawResult, dut: XtorDUT) -> Result:
        import numpy as np
        W = dut.norm_width()
        s='-' if self._sign<0 else ''

        result={}
        for isweep,(outer_val, sweep) in enumerate(self._sweep_plan.iter_sweeps()):
            result[outer_val]=swdict={}
            for trm in (self.inner, self.outer):
                swdict[f'{s}I_{trm[0].upper()} [A]'] = - self._sign*np.asarray(getattr(raw_result[f'dcswp{isweep}'],f'V{trm}'))
                swdict[f'V_{trm[0].upper()} [V]'] =  np.asarray(getattr(raw_result[f'dcswp{isweep}'],f'{trm}'))
                if W is not None:
                    swdict[f'{s}I_{trm[0].upper()}/W [A/m]'] = swdict[f'{s}I_{trm[0].upper()} [A]'] / W
        return result

    def _quickplot_mpl(self, result_main: Optional[Result], result_ref: Optional[Result],
                       yscale: str, ax=None, normalize_y=False):
        import numpy as np
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        s = '-' if self._sign < 0 else ''
        xkey = f'V_{self.inner[0].upper()} [V]'
        ykey = f'{s}I_D/W [A/m]' if normalize_y else f'{s}I_D [A]'
        olabel = f'V_{self.outer[0].upper()}'

        outer_vals = sorted(set(result_main or {}) | set(result_ref or {}))
        colors = plt.get_cmap('viridis')(np.linspace(0, .9, max(len(outer_vals), 1)))
        for color, outer_val in zip(colors, outer_vals):
            label = f'{olabel} = {outer_val:g} V'
            if result_ref is not None and outer_val in result_ref:
                r = result_ref[outer_val]
                y = np.abs(r[ykey]) if yscale == 'log' else r[ykey]
                ax.plot(r[xkey], y, '.', color=color,
                        label=(None if result_main and outer_val in result_main else label))
            if result_main is not None and outer_val in result_main:
                r = result_main[outer_val]
                y = np.abs(r[ykey]) if yscale == 'log' else r[ykey]
                ax.plot(r[xkey], y, '-', color=color, label=label)

        ax.set_yscale(yscale)
        ax.set_xlabel(xkey)
        ax.set_ylabel(f'|{ykey}|' if yscale == 'log' else ykey)
        ax.set_title(self.name)
        if outer_vals:
            ax.legend()
        return ax

class DCIdVg(DCSweepTB):
    DEFAULT_MAPPING = {'g':'gate', 'd':'drain', 'b':'gnd', 's':'gnd'}
    inner = 'gate'
    outer = 'drain'

    def __init__(self, name:str, sweep_plan: SweepPlan,
                    biases: Mapping[str, str|float]=DEFAULT_MAPPING, pol='n'):
        super().__init__(name=name, sweep_plan=sweep_plan, biases=biases, sign = (-1 if pol=='p' else 1))

    def quickplot_mpl(self, result_main: Optional[Result], result_ref: Optional[Result], ax=None, normalize_y:bool=False):
        return self._quickplot_mpl(result_main, result_ref, yscale='log', ax=ax, normalize_y=normalize_y)

class DCIdVd(DCSweepTB):
    DEFAULT_MAPPING = {'g':'gate', 'd':'drain', 'b':'gnd', 's':'gnd'}
    inner = 'drain'
    outer = 'gate'

    def __init__(self, name:str, sweep_plan: SweepPlan, 
                    biases: Mapping[str, str|float]=DEFAULT_MAPPING, pol='n'):
        super().__init__(name=name, sweep_plan=sweep_plan, biases=biases, sign = (-1 if pol=='p' else 1))

    def quickplot_mpl(self, result_main: Optional[Result], result_ref: Optional[Result], ax=None, normalize_y:bool=False):
        return self._quickplot_mpl(result_main, result_ref, yscale='linear', ax=ax, normalize_y=normalize_y)


    #def analyze_simulation_result#()

    #def get_analyses(self,simulation):
    #    analyses = []
    #    for _outer_val, sweep in self._sweep_plan.iter_sweeps():
    #        if not isinstance(sweep, SingleUniformSweep):
    #            raise NotImplementedError("DCIdVg only supports uniform sweeps for now.")
    #        analyses.append(simulation.dc(vgate=sweep.to_slice()))
    #    return analyses

if __name__ == '__main__':
    from dotenv import load_dotenv; load_dotenv()
    from importlib import resources
    from compyct.model.vamodel import XtorVaModel
    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.testbench import PDUT, XtorDUT
    from compyct.simulation.repeater import Repeater
    from compyct.definitions.testbench import XtorParamSchema
    from compyct.definitions.param_schema import ParamPatch
    from typing import Self
    with resources.as_file(resources.files("compyct.examples")/"trivial_xtor.va") as file_path: vapath=file_path
    #class TrivialXtorParamSchema(XtorParamSchema):
    #    name = "trivial_xtor"
    #    def norm_width(self,patch:ParamPatch[Self]): # type: ignore
    #        return patch.filled()['w']
    #txps = TrivialXtorParamSchema('trivial_xtor',{'l':{'units':'m'},'w':{'units':'m','default':5e-6}})

    txmod = XtorVaModel.from_va_file(vapath=vapath, ps_kwargs=dict(norm_width_expr='w'))
    dut=XtorDUT({'l':2e-6},ref=txmod)

    #txmod = VaModel('txtor','trivial_xtor',vafile=vapath,term_order=['d','g','s','b'],prefix='M',param_schema=txps)

    
    dcidvg=DCIdVg("IdVg",RectangularSweepPlan(slice(0, 1,.1),[.05,1]))
    sim=dcidvg.get_simulation(dut,txmod) #print(sim)
    repeater=Repeater.get_repeater(sim)
    raw_result=repeater.run_multi()
    result=dcidvg.process_raw_simulation_result(raw_result=raw_result,dut=dut)
    dcidvg.quickplot_mpl(result_main=result,result_ref=None, normalize_y=True)

    dcidvd=DCIdVd("IdVd",RectangularSweepPlan(slice(0,1,.1),[0,.2,.4,.6,.8,1]))
    sim=dcidvd.get_simulation(dut,txmod)
    repeater=Repeater.get_repeater(sim)
    raw_result=repeater.run_multi()
    result=dcidvd.process_raw_simulation_result(raw_result=raw_result,dut=dut)
    dcidvd.quickplot_mpl(result_main=result,result_ref=None, normalize_y=True)




    import matplotlib.pyplot as plt; plt.show()