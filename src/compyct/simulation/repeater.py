from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from compyct.util.inspice_util import Simulation
    from InSpice.Probe.WaveForm import Analysis

class Repeater():
    def __init__(self, simulation: Simulation): ...

    @staticmethod
    def get_repeater(simulation: Simulation):
        match simulation.simulator.SIMULATOR:
            case 'vacask':
                from compyct.simulation.vacask_interactive import VacaskRepeater
                from InSpice.Spice.Vacask.Simulation import VacaskSimulation
                return VacaskRepeater(cast('VacaskSimulation',simulation))
            case _:
                raise NotImplementedError(f"Repeater for {simulation.simulator.SIMULATOR} not implemented yet")
            
    def run_multi(self) -> dict[str,Analysis]: ...
    def alter_instance(self, instance:str, **alterations) -> None: ...
    def alter_model(self, model:str, **alterations) -> None: ...