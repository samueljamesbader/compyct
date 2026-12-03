
from compyct.definitions.testbench import AlterableStructure
from compyct.definitions.testbench import Embedding
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit, SubCircuit


class ShuntInSeriesEmbedding(Embedding):
    def __init__(self, series: dict[str, tuple[str, str|float]],
                 shunt: dict[tuple[str,str], tuple[str, str|float]]):
        self.series = series; self.shunt = shunt; super().__init__()

    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str])\
            -> tuple[AlterableStructure, dict[str,str]]:
        print("Initial netmap:", netmap)
        # Populate the series elements, obtaining the intermediate netmap for the shunt elements
        alts_ser, in_netmap = SeriesEmbedding(self.series).populate_subcircuit_additions(subcircuit, netmap)

        # Populate the shunt elements using the adjusted netmap
        alts_shu, netmap = ShuntEmbedding(self.shunt).populate_subcircuit_additions(subcircuit, in_netmap)
        return alts_ser + alts_shu, netmap
    
    def _to_outer_name(self, net: str) -> str:
        return f"{net}_outer" if net in self.series else net

class SeriesInShuntEmbedding(Embedding):
    def __init__(self, series: dict[str, tuple[str, str|float]],
                 shunt: dict[tuple[str,str], tuple[str, str|float]]):
        self.series = series; self.shunt = shunt; super().__init__()

    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str])\
            -> tuple[AlterableStructure, dict[str,str]]:
        # Populate the shunt elements first
        alts_shu, in_netmap = ShuntEmbedding(self.shunt).populate_subcircuit_additions(subcircuit, netmap)
        # Shunt embedding should not actually modify the netmap
        assert in_netmap == netmap, "Shunt embedding modified the netmap unexpectedly"

        # Now populate the series elements
        alts_ser, netmap = SeriesEmbedding(self.series).populate_subcircuit_additions(subcircuit, in_netmap)
        return alts_ser + alts_shu, netmap

    def _to_outer_name(self, net: str) -> str:
        return f"{net}_outer" if net in self.series else net

class SeriesEmbedding(Embedding):
    def __init__(self, series: dict[str, tuple[str, str|float]]):
        self.series = series
        super().__init__()

    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str])\
            -> tuple[AlterableStructure, dict[str,str]]:

        for nodeinner, (elt, value) in self.series.items():

            # Check appropriate and unique naming
            if (elt_type:=elt[0]) not in ('R','C','L'):
                raise ValueError(f"Unsupported element type {elt_type}")
            if (elt_name:=elt[1:]) == "":
                raise ValueError(f"Element name for {elt} should be at least two characters")

            # Add the series element to the subcircuit and update net namings accordingly
            getattr(subcircuit,elt_type)(elt[1:], netmap[nodeinner], nodeinner+"_inner", value)
            netmap = {k:(k+"_inner" if k==nodeinner else v) for k,v in netmap.items()}
        return AlterableStructure({}), netmap

    def _to_outer_name(self, net: str) -> str:
        return f"{net}_outer" if net in self.series else net


class ShuntEmbedding(Embedding):
    def __init__(self, shunt: dict[tuple[str,str], tuple[str, str|float]]):
        self.shunt = shunt
        super().__init__()

    def populate_subcircuit_additions(self, subcircuit: SubCircuit, netmap: dict[str,str])\
            -> tuple[AlterableStructure, dict[str,str]]:

        for (node1, node2), (elt, value) in self.shunt.items():

            # Check appropriate and unique naming
            if (elt_type:=elt[0]) not in ('R','C','L'):
                raise ValueError(f"Unsupported element type {elt_type}")
            if (elt_name:=elt[1:]) == "":
                raise ValueError(f"Element name for {elt} should be at least two characters")

            # Add the shunt element to the subcircuit
            getattr(subcircuit,elt_type)(elt[1:], netmap[node1], netmap[node2], value)

        return AlterableStructure({}), netmap
    
    def _to_outer_name(self, net: str) -> str: return net


if __name__ == "__main__":
    import dotenv; dotenv.load_dotenv()
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    from compyct.util.inspice_util import new_circuit
    from compyct.definitions.testbench import Model, AlterableStructure, NilEmbedding
    if TYPE_CHECKING:
        from compyct.definitions.param_schema import ParamPatchLike
    txmod = get_trivial_xtor_model()
    dut = txmod.get_dut()


    @Model.from_populate_function(['g', 'd', 's'])
    def resistor_network(circuit: Circuit,
                    Rg: float = 1, Rd: float = 1, Rs: float = 1):
        circuit.R('g',netmap['g'], 'n', 'Rg') # type: ignore
        circuit.R('d',netmap['d'], 'n', 'Rd') # type: ignore
        circuit.R('s',netmap['s'], 'n', 'Rs') # type: ignore


    circuit = new_circuit("test_circuit")
    netmap = {'g': 'gate', 'd': 'drain', 's': 'source', 'b': 'source'}
    ##emb = ShuntInSeriesEmbedding(series={'d': ('R1', 100)}, shunt={('g', 'd'): ('R2', 200)})
    #emb = SeriesInShuntEmbedding(series={'d': ('R1', 100)}, shunt={('g', 'd'): ('R2', 200)})
    ##emb = SeriesEmbedding(series={'d': ('R1', 100)})
    ##emb = ShuntEmbedding(shunt={('g', 'd'): ('R2', 200)})
    emb = NilEmbedding()
    alts = emb.add_to_circuit(circuit, netmap, dut=dut, model=resistor_network)
    print(circuit)
