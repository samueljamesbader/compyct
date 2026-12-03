from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from compyct.util.inspice_util import Simulation
    from compyct.definitions.testbench import AlterableStructure, ConnectedTestBench
    from InSpice.Probe.WaveForm import Analysis

class Repeater():
    def __init__(self, ctb: ConnectedTestBench, simulation: Simulation,
                 alterable_structure: AlterableStructure):
        self.ctb = ctb
        self.simulation = simulation
        self.alterable_structure = alterable_structure

    @staticmethod
    def get_repeater(ctb: ConnectedTestBench, simulation: Simulation,
                     alterable_structure: AlterableStructure) -> Repeater:
        match simulation.simulator.SIMULATOR:
            case 'vacask':
                from compyct.simulation.vacask_interactive import VacaskRepeater
                if TYPE_CHECKING: from compyct.util.inspice_util import VacaskSimulation
                return VacaskRepeater(ctb, cast('VacaskSimulation',simulation), alterable_structure)
            case _:
                raise NotImplementedError(f"Repeater for {simulation.simulator.SIMULATOR} not implemented yet")

    def alter_addressed(self, **kwargs) -> None:
        from compyct.definitions.param_schema import ParamPlace
        for (plc,addr), params in self.alterable_structure.alterable_addresses(kwargs.keys()).items():
            afunc = self.alter_instance if plc==ParamPlace.INSTANCE else self.alter_model
            afunc(":".join(addr).lower(), **{k:v for k,v in kwargs.items() if k in params})

    def run_analyses(self) -> Any:
        return self.ctb.process_raw_simulation_result(self.run_analyses_raw())

    def run_analyses_raw(self) -> dict[str,Analysis]:
        raise NotImplementedError("Repeater subclasses must implement run_analyses_raw()")
    def alter_instance(self, instance:str, **alterations) -> None:
        raise NotImplementedError("Repeater subclasses must implement alter_instance()")
    def alter_model(self, model:str, **alterations) -> None:
        raise NotImplementedError("Repeater subclasses must implement alter_model()")
