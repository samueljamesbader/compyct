from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from compyct.model.vamodel import XtorVaModel

_txps: XtorVaModel|None = None
def get_trivial_xtor_param_schema() -> XtorVaModel:
    global _txps
    if _txps is None:
        from importlib import resources
        from compyct.model.vamodel import XtorVaModel
        # TODO: vapath search path 
        with resources.as_file(resources.files("compyct.examples")/"trivial_xtor.va") as file_path:
            _txps = XtorVaModel.from_va_file(vapath=file_path, ps_kwargs=dict(norm_width_expr='w'))
    return _txps

type TrapState = dict[str,float]|None
type FltOrArr = float|np.ndarray

class TrivialXtor():
    def __init__(self, patch) -> None:
        self.patch=patch

    def qg_oa(self,VGS:FltOrArr,VDS:FltOrArr,T:float,trap_state:TrapState=None) -> FltOrArr:
        from scipy.constants import elementary_charge as q, Boltzmann as kb
        cg=self.patch['cg']
        n=self.patch['n']
        vt0=self.patch['vt0']
        gtrap=self.patch['gtrap']
        vth = kb*T/q
        if trap_state is None:
            vtshift=gtrap*(VDS-VGS)
        else:
            vtshift=gtrap*(trap_state['VD']-trap_state['VG'])
        return n*cg*vth*np.log(1+np.exp((VGS-vt0-vtshift)/(n*vth)))
    def v(self,VDS:FltOrArr,T:float) -> FltOrArr:
        u0=self.patch['u0']
        l=self.patch['l']
        vs=self.patch['vs']
        beta=2
        vu= u0 * VDS / l
        return vu/(1+(vu/vs)**beta)**(1/beta)
    def ID(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
           trap_state:TrapState=None) -> FltOrArr:
        w=self.patch['w']
        qg_oa=self.qg_oa(VGS=VG-VS,VDS=VD-VS,T=T,trap_state=trap_state)
        v = self.v(VD-VS,T)
        return w * qg_oa * v
    def GM(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
           trap_state:TrapState=None,traps_move:bool=True) -> FltOrArr:
        assert not traps_move
        l=self.patch['l']
        v = self.v(VD-VS,T)
        return self.Cgg(VD,VG,VS,VB,T,trap_state=trap_state)/l * v

    def Cgg(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
            trap_state:TrapState=None,traps_move:bool=False) -> FltOrArr:
        from scipy.constants import elementary_charge as q, Boltzmann as kb
        VGS=VG-VS
        w=self.patch['w']
        l=self.patch['l']
        cg=self.patch['cg']
        n=self.patch['n']
        vt0=self.patch['vt0']
        gtrap=self.patch['gtrap']
        vth = kb*T/q
        if traps_move: assert np.allclose(VD,VS), "VD==VS for CV"
        if trap_state is None:
            vtshift=gtrap*(VD-VG)
        else:
            vtshift=gtrap*(trap_state['VD']-trap_state['VG'])
        return w * l * cg / (1+np.exp((vt0+vtshift-VGS)/(n*vth)))
