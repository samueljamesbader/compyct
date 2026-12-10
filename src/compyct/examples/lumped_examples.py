
from typing import TYPE_CHECKING

from compyct.definitions.testbench import Model
if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit


@Model.from_populate_function(['t1', 't2', 'tb'])
def tpad_res_network(circuit: Circuit,
        t1: float = 1, t2: float = 1, tb: float = 1):
    circuit.R('t1','t1', 'n', 't1')
    circuit.R('t2','t2', 'n', 't2')
    circuit.R('tb','tb', 'n', 'tb')

@Model.from_populate_function(['s1', 's2', 'g'])
def tpad_resistor_attenuator(circuit: Circuit,
        A: float = 2, Z0: float = 50):
    """T-pad resistor attenuator model.
    
    Args:
        A: Voltage attenuation factor (e.g. A=2 means 6 dB).
        Z0: Characteristic impedance.
    """

    # TODO: add this to InSpice
    # it's already there for Circuit but not SubCircuit
    def parameter(self, name: str, expression: str) -> None:
        """Set a parameter."""
        self._parameters[str(name)] = str(expression)
    import types
    circuit.parameter = types.MethodType(parameter, circuit)

    # Note: these formulas can be derived from
    # https://en.wikipedia.org/wiki/T_pad
    # using the defintion of gammaT and expanding tanh() in exponentials
    # though there's probably a simpler source in some intro RF textbook 
    circuit.parameter('R12', 'Z0 * (A - 1) / (A + 1)')
    circuit.parameter('RG', 'Z0 * 2 * A / ((A + 1) * (A - 1))')

    circuit.R('1','s1', 'n', 'R12')
    circuit.R('2','s2', 'n', 'R12')
    circuit.R('g', 'g', 'n', 'RG')


if __name__ == "__main__":
    #print(TPadResistorNetwork.netlist_example())
    print(tpad_resistor_attenuator.netlist_example())