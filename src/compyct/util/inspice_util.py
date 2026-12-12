# This trivial module exists mainly to provide type hints
# for InSpice objects that don't have clear typing.

from typing import TYPE_CHECKING, Literal, Optional, cast

if TYPE_CHECKING:
    from InSpice.Spice.Simulation import Simulation as _InSpiceSimulation
    class Simulation(_InSpiceSimulation):
        def dc(self, run: Optional[bool]=False, analysis_name: Optional[str]=None, **kwargs): ...
        def spar(self, ports, frequencies=None, run: Optional[bool]=False,
                 analysis_name: Optional[str]=None, **kwargs): ...  # see compyct.simulation.spar_monkey
        def operating_point(self, run: Optional[bool]=False, analysis_name: Optional[str]=None,
                            nodeset: str|dict|None=None, store: Optional[str]=None): ...  # see compyct.simulation.spar_monkey
        def noise(self, output_node, ref_node, src, variation=None, points=None,
                  start_frequency=None, stop_frequency=None, points_per_summary=None,
                  frequencies=None, run: Optional[bool]=False, analysis_name: Optional[str]=None,
                  **kwargs): ...  # see compyct.simulation.spar_monkey
    from InSpice.Spice.Vacask.Simulation import VacaskSimulation as _InSpiceVacaskSimulation
    class VacaskSimulation(Simulation): ...
    from InSpice.Spice.Netlist import Circuit as _InSpiceCircuit, Node
    type NodeLike = Node|str|int
    class Circuit(_InSpiceCircuit):
        def R(self, name:str, netp: NodeLike, netm: NodeLike, r:float|str): ...
        def V(self, name:str, netp: NodeLike, netm: NodeLike, dc:float): ...
        def I(self, name:str, netp: NodeLike, netm: NodeLike, dc:float): ...
    from InSpice.Spice.Netlist import SubCircuit as _SubCircuit
    class SubCircuit(_SubCircuit, Circuit): ...

def simulation_from_circuit(circuit, sim_backend='vacask', temp_C: float|None = None) -> Simulation:
    """Create a simulation of ``circuit``.

    ``temp_C`` sets the circuit temperature [°C]; if None, the simulator default is used.
    """
    from InSpice.Spice.Simulator import Simulator as _Simulator
    import compyct.simulation.spar_monkey  # noqa: F401 -- adds Simulation.spar
    kwargs = {} if temp_C is None else {'temperature': temp_C}
    return cast('Simulation',_Simulator.factory(simulator='vacask').simulation(circuit, **kwargs))

def new_circuit(*args,**kwargs) -> Circuit:
    from InSpice.Spice.Netlist import Circuit as _Circuit
    return cast('Circuit',_Circuit(*args,**kwargs))

def new_subcircuit(*args,**kwargs) -> SubCircuit:
    from InSpice.Spice.Netlist import SubCircuit as _SubCircuit
    return cast('SubCircuit',_SubCircuit(*args,**kwargs))