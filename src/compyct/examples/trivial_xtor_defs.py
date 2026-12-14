from typing import TYPE_CHECKING, Any

from compyct.util.rf_util import y2s
import numpy as np


if TYPE_CHECKING:
    from compyct.model.vamodel import XtorVaModel
    from compyct.definitions.param_schema import ParamPatch
    from compyct.definitions.testbench import XtorParamSchema
    from compyct.definitions.testbench import Result, TestBench

_txmod: XtorVaModel[XtorParamSchema]|None = None
def get_trivial_xtor_model() -> XtorVaModel[XtorParamSchema]:
    global _txmod
    if _txmod is None:
        from importlib import resources
        from compyct.model.vamodel import XtorVaModel
        # TODO: vapath search path 
        with resources.as_file(resources.files("compyct.examples")) as trivial_parent_path:
            _txmod = XtorVaModel.from_va_file(vapath=trivial_parent_path/"trivial_xtor.va",
                  ps_kwargs=dict(norm_width_expr='w'),
                  ps_yaml=trivial_parent_path/"trivial_xtor.schema.yaml")
    return _txmod

type TrapState = dict[str,float]|None
type FltOrArr = float|np.ndarray
type CmplxOrArr = complex|np.ndarray

class TrivialXtor():
    """Analytical model of trivial_xtor.va, for validating testbenches against simulation.

    Equations from ``docs/source/trivial_xtor.md``.
    """
    def __init__(self, patch: ParamPatch[XtorParamSchema]) -> None:
        self.patch=patch

    def qg_oa(self,VGS:FltOrArr,VDS:FltOrArr,T:float,trap_state:TrapState=None) -> FltOrArr:
        from scipy.constants import elementary_charge as q, Boltzmann as kb
        cg=self.patch.f['cg']
        n=self.patch.f['n']
        vt0=self.patch.f['vt0']
        gtrap=self.patch.f['gtrap']
        vth = kb*T/q
        if trap_state is None:
            vtshift=gtrap*(VDS-VGS)
        else:
            vtshift=gtrap*(trap_state['VD']-trap_state['VG'])
        return n*cg*vth*np.log(1+np.exp((VGS-vt0-vtshift)/(n*vth)))
    def v(self,VDS:FltOrArr,T:float) -> FltOrArr:
        u0=self.patch.f['u0']
        l=self.patch.f['l']
        vs=self.patch.f['vs']
        beta=2
        vu= u0 * VDS / l
        return vu/(1+(vu/vs)**beta)**(1/beta)
    def ID(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
           trap_state:TrapState=None) -> FltOrArr:
        w=self.patch.f['w']
        qg_oa=self.qg_oa(VGS=VG-VS,VDS=VD-VS,T=T,trap_state=trap_state)
        v = self.v(VD-VS,T)
        return w * qg_oa * v
    def GM(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
           trap_state:TrapState=None,traps_move:bool=True) -> FltOrArr:
        assert not traps_move
        l=self.patch.f['l']
        v = self.v(VD-VS,T)
        return self.Cgs(VD,VG,VS,VB,T,trap_state=trap_state)/l * v
    def Gds(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
           trap_state:TrapState=None,traps_move:bool=True) -> FltOrArr:
        # High-frequency case: traps (and hence qg_oa) are frozen at the operating
        # point, so only the velocity term depends on VDS.
        #   v = vu * (1+x)^(-1/beta),  x = (vu/vs)^beta
        #   dv/dvu = (1+x)^(-1/beta-1),  dvu/dVDS = u0/l
        assert not traps_move
        w=self.patch.f['w']
        u0=self.patch.f['u0']
        l=self.patch.f['l']
        vs=self.patch.f['vs']
        beta=2
        VDS=VD-VS
        vu= u0 * VDS / l
        dv_dvds = (u0/l) * (1+(vu/vs)**beta)**(-1/beta-1)
        qg_oa=self.qg_oa(VGS=VG-VS,VDS=VDS,T=T,trap_state=trap_state)
        return w * qg_oa * dv_dvds
    #def G0(self,VD:FloatOrArray,VG:FloatOrArray,VS:FloatOrArray,VB:FloatOrArray,T:float,
    #       trap_state:TrapState=None,traps_move:bool=True) -> FloatOrArray:
    #    assert not traps_move
    #    u0=self.patch.f['u0']
    #    l=self.patch.f['l']
    #    vs=self.patch.f['vs']
    #    beta=2
    #    #vu= u0 * VDS / l
    #    #return vu/(1+(vu/vs)**beta)**(1/beta)

    def VG_for_ID(self,ID:float,VD:float,VS:float,VB:float,T:float) -> float:
        """Gate voltage at which the DC drain current is ID (inverse of ID(), traps at DC)."""
        from scipy.constants import elementary_charge as q, Boltzmann as kb
        w=self.patch.f['w']; cg=self.patch.f['cg']; n=self.patch.f['n']
        vt0=self.patch.f['vt0']; gtrap=self.patch.f['gtrap']
        vth = kb*T/q
        VDS=VD-VS
        # ID = w * n*cg*vth*ln(1+exp(u)) * v,  u = (VGS - vt0 - gtrap*(VDS-VGS))/(n*vth)
        softplus = ID/(w*n*cg*vth*float(self.v(VDS,T)))
        if not softplus > 0: raise ValueError(f"ID={ID} not reachable at VDS={VDS}")
        u = np.log(np.expm1(softplus))
        return float((u*n*vth + vt0 + gtrap*VDS)/(1+gtrap)) + VS

    def Cgg(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
            trap_state:TrapState=None,traps_move:bool=False) -> FltOrArr:
        """Total gate capacitance dQg/dVg = Cgs + Cgd."""
        return (self.Cgs(VD,VG,VS,VB,T,trap_state=trap_state,traps_move=traps_move)
                + self.Cgd(VD,VG,VS,VB,T,trap_state=trap_state,traps_move=traps_move))

    def Cgd(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
            trap_state:TrapState=None,traps_move:bool=False) -> FltOrArr:
        """Gate-drain capacitance (constant cgd0)."""
        return self.patch.f['cgd0'] + 0*np.asarray(VG-VD)

    def Cgs(self,VD:FltOrArr,VG:FltOrArr,VS:FltOrArr,VB:FltOrArr,T:float,
            trap_state:TrapState=None,traps_move:bool=False) -> FltOrArr:
        """Intrinsic (channel) gate capacitance, all of which is in the g-s branch."""
        from scipy.constants import elementary_charge as q, Boltzmann as kb
        VGS=VG-VS
        w=self.patch.f['w']
        l=self.patch.f['l']
        cg=self.patch.f['cg']
        n=self.patch.f['n']
        vt0=self.patch.f['vt0']
        gtrap=self.patch.f['gtrap']
        vth = kb*T/q
        if traps_move: assert np.allclose(VD,VS), "VD==VS for CV"
        if trap_state is None:
            vtshift=gtrap*(VD-VG)
        else:
            vtshift=gtrap*(trap_state['VD']-trap_state['VG'])
        return w * l * cg / (1+np.exp((vt0+vtshift-VGS)/(n*vth)))

    def eval_testbench[R: Result](self, tb: TestBench[R])->R:
        from compyct.testbenches.dc_iv import DCSweepTB
        if isinstance(tb, DCSweepTB):
            T = tb.temp_C + 273.15
            W = self.patch.param_schema.norm_width(self.patch)
            s = '-' if tb._sign<0 else ''
            for term, voltage_or_net in tb._biases.items():
                if not (isinstance(voltage_or_net, (int, float))
                        or voltage_or_net in (tb.inner, tb.outer, 'gnd')):
                    raise ValueError(f"Unrecognized bias {voltage_or_net!r} for terminal {term!r}")

            data: dict[float, dict[str, np.ndarray]] = {}
            for outer_val, sweep in tb._sweep_plan.iter_sweeps():
                inner_vals = sweep.to_numpy()
                netvolts = {tb.inner: inner_vals, tb.outer: outer_val, 'gnd': 0.0}
                V = {term: np.broadcast_to(netvolts.get(v, v), inner_vals.shape) # type: ignore
                     for term, v in tb._biases.items()}
                ID = self.ID(V['d'], V['g'], V['s'], V['b'], T, trap_state=None)
                # Currents flowing into each DUT terminal
                Iterm = {'d': ID, 'g': 0*ID, 's': -ID, 'b': 0*ID}

                data[float(outer_val)] = swdict = {}
                for net in (tb.inner, tb.outer):
                    t = net[0].upper()
                    Inet = sum((Iterm[term] for term, v in tb._biases.items() if v == net),
                               start=np.zeros_like(inner_vals))
                    swdict[f'{s}I_{t} [A]'] = tb._sign*Inet
                    swdict[f'V_{t} [V]'] = np.asarray(netvolts[net], dtype=float)*np.ones_like(inner_vals)
                    if W is not None:
                        swdict[f'{s}I_{t}/W [A/m]'] = swdict[f'{s}I_{t} [A]'] / W
            return tb.resultant(data=data, testbench=tb.registry_key(), name=tb.name, # type: ignore
                                sign=tb._sign, inner=tb.inner, outer=tb.outer,
                                temp_C=float(tb.temp_C))
        from compyct.testbenches.spar import IDriveXtorSParTB, VDriveXtorSParTB
        from compyct.testbenches.noise import XtorIDriveFlickerTB, XtorVDriveFlickerTB
        from compyct.testbenches.noise import XtorIDriveNoiseFigureTB, XtorVDriveNoiseFigureTB
        if isinstance(tb, (VDriveXtorSParTB, IDriveXtorSParTB)):
            freq=tb.freq_sweep.to_numpy()
            w=2*np.pi*freq
            sdata={}
            for bias, kw in self._biased_nport_points(tb):
                # High frequency: traps frozen (H=0)
                y11, y12, y21, y22 = self.Y_ext(w, H=0, **kw)
                r=sdata[bias]={}
                r['S11'],r['S12'],r['S21'],r['S22'] = (np.asarray(s,dtype=complex) for s in
                    y2s(y11=y11, y12=y12, y21=y21, y22=y22, z0=tb.Z0))
            return tb.resultant(freq=freq, data=sdata, testbench=tb.registry_key(), name=tb.name, # type: ignore
                                outer=tb.sweep_plan.outer, inner=tb.sweep_plan.inner,
                                temp_C=float(tb.temp_C), Z0=float(tb.Z0))
        elif isinstance(tb, (XtorVDriveFlickerTB, XtorIDriveFlickerTB)):
            # External gate AC-shorted by port 1's source, drain open: the drain current noise
            # (flicker_noise(fnscale*VGS, 1)) sees only y22, and the rg thermal noise, in series
            # with port 1's source, sees the same transfer as the input, v_out = -(y21/y22) v_in.
            # At these low frequencies the traps matter.
            from scipy.constants import Boltzmann as kb
            freq=tb.freq_sweep.to_numpy()
            w=2*np.pi*freq
            ndata={}
            for bias, kw in self._biased_nport_points(tb):
                _, _, y21, y22 = self.Y_ext(w, H=self.H_trap(w), **kw)
                sid = self.S_ID(w, **kw)
                svg = 4*kb*kw['T']*self.patch.f['rg']
                svout = (sid + np.abs(y21)**2*svg)/np.abs(y22)**2
                gain = np.abs(y21/y22)**2
                ndata[bias] = {'Svout': svout, 'gain': gain, 'Svin': svout/gain}
            return tb.resultant(freq=freq, data=ndata, testbench=tb.registry_key(), name=tb.name, # type: ignore
                                outer=tb.sweep_plan.outer, inner=tb.sweep_plan.inner,
                                temp_C=float(tb.temp_C))
        elif isinstance(tb, (XtorVDriveNoiseFigureTB, XtorIDriveNoiseFigureTB)):
            from compyct.util.noise_util import noise_params_from_abcd_noise
            freq=tb.freq_sweep.to_numpy()
            w=2*np.pi*freq
            ndata={bias: noise_params_from_abcd_noise(*self.abcd_noise(w, **kw))
                   for bias, kw in self._biased_nport_points(tb)}
            return tb.resultant(freq=freq, data=ndata, testbench=tb.registry_key(), name=tb.name, # type: ignore
                                outer=tb.sweep_plan.outer, inner=tb.sweep_plan.inner,
                                outer_unit=tb.sweep_unit(tb.sweep_plan.outer),
                                inner_unit=tb.sweep_unit(tb.sweep_plan.inner),
                                temp_C=float(tb.temp_C))
        else:
            raise NotImplementedError(f"Evaluation for testbench type {type(tb).__name__} is not implemented")

    def H_trap(self, w: FltOrArr) -> CmplxOrArr:
        """Small-signal transfer V(trap)/V(d,g') = 1/(1+jw*ttrap) (rtrap=1)."""
        return 1/(1+1j*w*self.patch.f['ttrap'])

    def Y_int(self, w: FltOrArr, H: CmplxOrArr, VD: float, VG: float, VS: float, VB: float, T: float):
        """Intrinsic Y-parameters (y11, y12, y21, y22), ports (g',s), (d,s), at angular frequency
        w, with trap transfer H (0 for frozen traps, see H_trap).  The trap shifts the threshold
        by gtrap*H*(vd-vg'), and dID/dVT = -gm, dQg/dVT = -Cgs."""
        kw: dict[str,Any] = dict(VD=VD, VG=VG, VS=VS, VB=VB, T=T)
        gtrap = self.patch.f['gtrap']
        cgs = self.Cgs(**kw)
        cgd = self.Cgd(**kw)
        gm = self.GM(**kw, traps_move=False)
        gds = self.Gds(**kw, traps_move=False)
        return (1j*w*(cgs*(1+gtrap*H) + cgd), -1j*w*(cgd + cgs*gtrap*H),
                gm*(1+gtrap*H) - 1j*w*cgd, gds - gm*gtrap*H + 1j*w*cgd)

    def S_ID(self, w: FltOrArr, VD: float, VG: float, VS: float, VB: float, T: float) -> FltOrArr:
        """One-sided PSD of the drain current noise [A²/Hz] at angular frequency w: flicker,
        fnscale*|VGS|/f, plus channel thermal, 4kT*gamma*gm (gm with frozen traps)."""
        from scipy.constants import Boltzmann as kb
        flicker = self.patch.f['fnscale']*np.abs(VG-VS)/(w/(2*np.pi))
        gm = self.GM(VD=VD, VG=VG, VS=VS, VB=VB, T=T, traps_move=False)
        return flicker + 4*kb*T*self.patch.f['gamma']*gm

    def abcd_noise(self, w: FltOrArr, **kw):
        """ABCD noise correlations ``(Sv, Si, C)`` (see docs/source/noise_math.md), ports (g,s),
        (d,s), at angular frequency w, with the traps moving.

        Referred to the intrinsic input, the drain current noise i_d is ``e' = i_d/y21`` (the
        input voltage that would produce it) and ``i' = y11 e'`` (the input current that would);
        the rg thermal noise e_rg and rg itself are in series ahead of that, so
        ``e = e_rg + e' + rg i'`` and ``i = i'``, with Y the intrinsic Y-parameters."""
        from scipy.constants import Boltzmann as kb
        y11, _, y21, _ = self.Y_int(w, H=self.H_trap(w), **kw)
        rg = self.patch.f['rg']
        se = self.S_ID(w, **kw)/np.abs(y21)**2
        Sv = 4*kb*kw['T']*rg + np.abs(1 + rg*y11)**2*se
        Si = np.abs(y11)**2*se
        C = (1 + rg*y11)*np.conj(y11)*se
        return Sv, Si, C

    def Y_ext(self, w: FltOrArr, H: CmplxOrArr, **kw):
        """Extrinsic Y-parameters, ports (g,s), (d,s): Y_int with rg in series with the gate."""
        y11, y12, y21, y22 = self.Y_int(w, H, **kw)
        rg = self.patch.f['rg']
        D = 1 + rg*y11
        return y11/D, y12/D, y21/D, (y22 + rg*(y11*y22 - y12*y21))/D

    def _biased_nport_points(self, tb):
        """For a BiasedNPortMixin testbench with ports (g,s), (d,s): yields, for each bias point,
        its ``(outer_val, inner_val)`` key and the terminal voltages and temperature as keyword
        arguments for the small-signal quantities, solving for VG under an IDriveConstraint."""
        from compyct.testbenches.biased_nport_helper import IDriveConstraint
        # The small-signal analytics assume port1=(g,s), port2=(d,s)
        assert tuple(tb.ports)==(('g','s'), ('d','s')), \
            f"Analytical small-signal model only implemented for ports=(('g','s'), ('d','s'))"
        for term, voltage_or_net in tb.biases.items():
            if isinstance(voltage_or_net, IDriveConstraint):
                if (term, voltage_or_net.terminal) != ('g', 'd'):
                    raise ValueError("Analytical model only implements a gate voltage set by the drain current")
            elif not (isinstance(voltage_or_net, (int, float))
                    or voltage_or_net in (tb.sweep_plan.inner, tb.sweep_plan.outer, 'gnd')):
                raise ValueError(f"Unrecognized bias {voltage_or_net!r} for terminal {term!r}")
        T = tb.temp_C + 273.15
        iscale = self.patch.param_schema.norm_width(self.patch) \
            if getattr(tb, 'normalized_current', False) else 1.0
        for outer_val, inner_val in tb.sweep_plan.iter_values():
            netvolts = {tb.sweep_plan.outer: outer_val, tb.sweep_plan.inner: inner_val, 'gnd': 0.0}
            V = {term: float(netvolts.get(v, v)) for term, v in tb.biases.items() # type: ignore
                 if not isinstance(v, IDriveConstraint)}
            if isinstance(c:=tb.biases['g'], IDriveConstraint):
                ID = float(netvolts.get(c.value, c.value))*iscale # type: ignore
                V['g'] = self.VG_for_ID(ID, VD=V['d'], VS=V['s'], VB=V['b'], T=T)
                if not (c.vmin < V['g']-V['s'] < c.vmax):
                    raise ValueError(f"I_D={ID} needs VGS={V['g']-V['s']}, outside ({c.vmin}, {c.vmax})")
            # High-frequency small-signal: traps frozen at the operating point
            yield (float(outer_val), float(inner_val)), \
                dict(VD=V['d'],VG=V['g'],VS=V['s'],VB=V['b'],T=T)

    # Below is an OLD implementation of the analog to eval_testbench
    # based on a different framework
    #def evaluate_template(self,simtemp):
    #    w=self.patch.f['w']
    #    T=simtemp.temp+273.15
        #if isinstance(simtemp,DCIdVgTemplate):
        #    results={}
        #    start,step,stop=simtemp.vg_range
        #    VG=np.arange(start,stop+1e-6,step)
        #    for vd in simtemp.vd_values:
        #        for sdir in ('f','r'):
        #            results[(vd,sdir)]=pd.DataFrame({'VG':VG,
        #                                      'ID/W [uA/um]':self.ID(vd,VG,0,0,T,trap_state=None)/w,
        #                                      'GM/W [uS/um]':self.ID(vd,VG,0,0,T,trap_state=None)/w*np.nan,
        #                                      })
        #    return results

        #elif isinstance(simtemp,DCIdVdTemplate):
        #    results={}
        #    for vg in simtemp.vg_values:
        #        for sdir in ('f','r'):
        #            start,step,stop=simtemp.vd_range[(vg,sdir)]
        #            VD=np.arange(start,stop+1e-6,step)
        #            results[(vg,sdir)]=pd.DataFrame({'VD':VD,'ID/W [uA/um]':self.ID(VD,vg,0,0,T,trap_state=None)/w})
        #    return results

        #elif isinstance(simtemp,CVTemplate):
        #    results={}
        #    start,step,stop=simtemp.vg_range
        #    VG=np.arange(start,stop+1e-6,step)
        #    results[0]=pd.DataFrame({'VG':VG,'Cgg [fF/um]':self.Cgg(0,VG,0,0,T,trap_state=None)/w * 1e9})
        #    return results

        #elif isinstance(simtemp,IdealPulsedIdVdTemplate):
        #    results={}
        #    start,step,stop=simtemp.vd_range
        #    VD=np.arange(start,stop+1e-6,step)
        #    for vg in simtemp.vg_values:
        #        for sdir in ('f','r'):
        #            results[(vg,sdir)]=pd.DataFrame({'VD':VD,'ID/W [uA/um]':self.ID(VD,vg,0,0,T,
        #                                     trap_state={'VD':simtemp.vdq,'VG':simtemp.vgq,'VS':0})/w})
        #    return results

        #elif isinstance(simtemp,SParVFreqTemplate):
        #    results={}

        #    fstart=spicenum_to_float(simtemp.fstart)
        #    fstop=spicenum_to_float(simtemp.fstop)
        #    freq=np.power(10,np.arange(np.log10(fstart),np.log10(fstop)+1e-6,1/simtemp.pts_per_dec))
        #    w=2*np.pi*freq

        #    vg,vd=simtemp.outer_values[0]
        #    Cgs=self.Cgg(VD=vd,VG=vg,VS=0,VB=0,T=T)
        #    print(f"CGS: {Cgs}")
        #    gm=self.GM(VD=vd,VG=vg,VS=0,VB=0,T=T,traps_move=False)

        #    results[(vg,vd)]=pd.DataFrame({
        #        'freq':freq,
        #        'Y11':1j*w*Cgs,
        #        'Y12':freq*0,
        #        'Y21':gm,
        #        'Y22': freq*np.nan
        #    })
        #    return results
        #elif isinstance(simtemp,SParVBiasTemplate):
        #    results={}

        #    freq=np.array([spicenum_to_float(simtemp.fstart)])
        #    w=2*np.pi*freq

        #    for vg,vd in simtemp.outer_values:
        #        Cgs=self.Cgg(VD=vd,VG=vg,VS=0,VB=0,T=T)
        #        print(f"CGS: {Cgs}")
        #        gm=self.GM(VD=vd,VG=vg,VS=0,VB=0,T=T,traps_move=False)

        #        results[(vg,vd)]=pd.DataFrame({
        #            'freq':freq,
        #            'Y11':1j*w*Cgs,
        #            'Y12':freq*0,
        #            'Y21':gm,
        #            'Y22': freq*np.nan
        #        })
        #    return results
        #elif isinstance(simtemp, LFNoiseVFreqTemplate):
        #    results={}

        #    fstart=spicenum_to_float(simtemp.fstart)
        #    fstop=spicenum_to_float(simtemp.fstop)
        #    freq=np.power(10,np.arange(np.log10(fstart),np.log10(fstop)+1e-6,1/simtemp.pts_per_dec))
        #    w=2*np.pi*freq

        #    vg,vd=simtemp.outer_values[0]
        #    fnscale=self.patch.f['fnscale']
        #    gm=self.GM(VD=vd,VG=vg,VS=0,VB=0,T=T,traps_move=False)

        #    results[(vg,vd)]=pd.DataFrame({
        #        'freq':freq,
        #        'sid [A^2/Hz]': fnscale*vg/freq,
        #        'svg [V^2/Hz]': fnscale*vg/freq/gm**2,
        #        'gain [A/V]': gm*(0*freq+1)
        #    })
        #    return results
        #elif isinstance(simtemp, LFNoiseVBiasTemplate):
        #    results={}

        #    freq=np.array([float(simtemp.fstart)])
        #    w=2*np.pi*freq

        #    fnscale=self.patch.f['fnscale']
        #    for vg,vd in simtemp.outer_values:
        #        gm=self.GM(VD=vd,VG=vg,VS=0,VB=0,T=T,traps_move=False)

        #        results[(vg,vd)]=pd.DataFrame({
        #            'freq':freq,
        #            'sid [A^2/Hz]': fnscale*vg/freq,
        #            'svg [V^2/Hz]': fnscale*vg/freq/gm**2,
        #            'gain [A/V]': gm*(0*freq+1)
        #        })
        #    return results



        #elif isinstance(simtemp,JointTemplate):
        #    return {k:self.evaluate_template(subsimtemp) for k,subsimtemp in simtemp.subtemplates.items()}
