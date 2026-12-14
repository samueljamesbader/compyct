
from typing import TYPE_CHECKING

from compyct.definitions.testbench import Embedding, Model, NilEmbedding
from compyct.definitions.testbench import AlterableStructure

if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit
    from compyct.definitions.param_schema import ParamPatchLike
    from compyct.definitions.param_schema import ParamDefLike


class SubcircuitModel(Model):
    pass

class SimplifierSubCircuitModel(SubcircuitModel):

    """ Wraps a core model inside a subcircuit,
    allowing for parameter transformations and the addition of new parameters.

    Note: the model statement is place inside the subcircuit defined by this wrapper,
    which allows the wrapped/core model parameters to depend on the instance parameters
    of the subcircuit instance.  Caveat: this means the simulator cannot use a shared
    model across multiple instances of the subcircuit, so it affect the elaboration
    speed and memory usage for very large circuits.
    
    Note on how the parameters are handled:
      - The subcircuit wrapper line lists all independent instance parameters and all
        new model parameters and all model parameters required for evaluating other
        model parameters, and the inner parameters defined by transformations, as well
        as reaccepting externally overriden model parameters.
      - The inner model line reaccepts all inner instance params exposed by wrapper
      - The inner instance line reaccepts all inner model parameters exposed by wrapper

    """

    def __init__(self, core_model: Model,
                 new_params: dict[str,ParamDefLike],
                 transformations: dict[str, str],
                 subckt_name: str = "simplifier",
                 embedding: Embedding = NilEmbedding(),
                 ps_kwargs: dict = {}):
        self.core_model = core_model
        self.subckt_name = subckt_name

        core_pdict = core_model.param_schema._pdict
        core_pdict = dict(**new_params,
                          **{k: v for k, v in core_pdict.items()
                             if k not in transformations and k not in new_params})
        super().__init__(model_name=subckt_name, term_order=core_model.term_order,
                         param_schema=type(core_model.param_schema)(
                             core_model.param_schema.name+ "_simplified", core_pdict, **ps_kwargs))
        self._dependencies = set()
        for tto,tfro in transformations.items():
            self._dependencies|=set(self.param_schema.setup_expr(tto, tfro))
        
        self._new_params = list(new_params.keys())
        self.transformations = transformations
        self.embedding = embedding

    def add_to_circuit(self, circuit: Circuit, netmap: dict[str,str],
            iparams: ParamPatchLike, override_mparams: ParamPatchLike = {}, name: str|None = None) -> AlterableStructure:
        from compyct.util.inspice_util import new_subcircuit
        from compyct.definitions.param_schema import ParamPlace
        from InSpice.Spice.BasicElement import SubCircuitElement
        name = name or "1"

        if self.subckt_name in circuit._subcircuits:
            raise NameError(f"Subcircuit {self.subckt_name} already defined")

        # Build the subcircuit, with the core model inside it connected directly to the ports
        terminals = list(netmap.keys())
        params_on_subckt = dict(**self.param_schema.get_defaults_patch(only_keys=
                    list(self.param_schema.get_instance_params())+\
                        self._new_params+list(self._dependencies)),
                        **self.transformations,**override_mparams)
        subckt = new_subcircuit(self.subckt_name, *terminals,**params_on_subckt)
        emb_alts, core_netmap = self.embedding.populate_subcircuit_additions(subckt,{t:t for t in terminals})
        inner_alts = self.core_model.add_to_circuit(subckt, core_netmap,
                        iparams={k:k for k in self.core_model.param_schema.get_instance_params()
                                 if k in params_on_subckt},
                        override_mparams={k:k for k in self.core_model.param_schema.get_model_params()
                                          if k in params_on_subckt})
        circuit.subcircuit(subckt)

        # Instantiate the subcircuit in the outer circuit
        inst = SubCircuitElement(circuit, name, self.subckt_name,
                                 *[netmap[t] for t in terminals],**iparams)
        
        # TODO: figure out mfactor for both spectre vs vacask
        a= (inner_alts+emb_alts).without(params_on_subckt).nested(inst.name)+\
               AlterableStructure({(ParamPlace.INSTANCE, (inst.name,)): frozenset(params_on_subckt)})
        return a

if __name__ == '__main__':
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    from compyct.definitions.testbench import XtorDUT, XtorModel
    from compyct.testbenches.dc_iv import DCIdVd
    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.param_schema import ParamDef, ParamPlace
    from typing import cast
    import dotenv; dotenv.load_dotenv()

    txmod = get_trivial_xtor_model()
    simpmod = cast(XtorModel,SimplifierSubCircuitModel(core_model=txmod,
          new_params={'vknee':
                ParamDef(default=.2,place=ParamPlace.MODEL,dtype=float,
                         units='V',description='knee voltage')},
          transformations={'u0': 'vs*l/vknee'},
          ps_kwargs={'norm_width_expr':'w'}
          ))
    dut=XtorDUT({'l':2e-6,'vknee': 0.1},ref=simpmod)
    #dut=XtorDUT({'l':2e-6},ref=simpmod)
    
    dcidvd=DCIdVd("IdVd",RectangularSweepPlan(slice(0,1,.1),[1]))
    repeater=dcidvd.get_repeater(dut,simpmod)
    print(repeater.simulation)
    result=repeater.run_analyses()
    dcidvd.quickplot_mpl(result_main=result,result_ref=None, normalize_y=True)

    from matplotlib import pyplot as plt
    plt.show()