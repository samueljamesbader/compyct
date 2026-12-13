from functools import cached_property

from compyct.definitions.sweep import Sweep1D, ZeroSweepPlan
from compyct.definitions.testbench import Result
from typing import TYPE_CHECKING, Any, ClassVar, Mapping
from compyct.util.numbers import DEFAULT_TEMP_C
from compyct.definitions.testbench import NilEmbedding, TestBench
from compyct.testbenches.biased_nport_helper import BiasedNPortMixin, IDriveConstraint
from compyct.testbenches.spar import XtorIDriveScaleMixin
from compyct.util.serialize import NDArrayFloat  # noqa: TC001 -- needed at runtime, see compyct.util.serialize
if TYPE_CHECKING:
    from compyct.definitions.sweep import Sweep1DLike, SweepPlan
    from compyct.definitions.testbench import DUT, Embedding, Model
    from compyct.definitions.testbench import AlterableStructure, RawResult
    from compyct.util.inspice_util import Circuit, Simulation
    from collections.abc import Iterable
    from matplotlib.axes import Axes
    from compyct.definitions.plotting import PlotSeries


class FlickerResult(Result, kw_only=True):
    freq: NDArrayFloat
    """Frequencies [Hz], shared by all bias points."""
    data: dict[tuple[float,float], dict[str, NDArrayFloat]]
    """``{(outer_val, inner_val): {'Svout': ..., 'gain': ..., 'Svin': ...}}``, each array indexed
    by frequency: the one-sided voltage noise PSD at the open port 2 [V²/Hz], the power gain
    |V(port 2)/V(port 1)|², and the PSD referred to the port 1 voltage, Svout/gain [V²/Hz]."""
    name: str
    outer: str|None
    inner: str|None
    temp_C: float


class OpenOutputNoiseTB[R: Result](TestBench[R],BiasedNPortMixin):
    """Base for small-signal noise testbenches of a biased two-port whose output, port 2, is
    left open: its voltage noise is the output of the noise analyses.

    Since port 2 is open, any bias on its terminals must come through a bias tee (i.e. not share
    its net), otherwise the bias source shorts the output and the noise is zero.  Subclasses
    provide the port 1 network (``_port1_func``), the analyses and the result processing.
    """
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]],
                    biases: Mapping[str, str|float|IDriveConstraint],
                    bias_sweep_plan: SweepPlan = ZeroSweepPlan(), gnd_at:str|None = 'port1m',
                    temp_C: float = DEFAULT_TEMP_C,
                    embedding: Embedding = NilEmbedding()):
        super().__init__(name, embedding=embedding)
        if len(ports) != 2:
            raise ValueError(f"{type(self).__name__} needs exactly two ports, got {len(ports)}")
        self.freq_sweep = Sweep1D(freq_sweep)
        self.sweep_plan = bias_sweep_plan
        self.temp_C = temp_C
        self.ports = ports
        self.biases = biases
        self.gnd_at = gnd_at

    @cached_property
    def _freqs(self) -> NDArrayFloat:
        return self.freq_sweep.to_numpy()

    def sweep_unit(self, sweep_name: str|None) -> str:
        """The unit of a bias sweep: 'A' (or 'A/m' with normalized_current) for a current forced
        by an IDriveConstraint, else 'V'; '' for no sweep."""
        if sweep_name is None:
            return ''
        if any(isinstance(b, IDriveConstraint) and b.value == sweep_name for b in self.biases.values()):
            return 'A/m' if getattr(self, 'normalized_current', False) else 'A'
        return 'V'

    def _port1_func(self, circuit: Circuit, portp: str, portm: str):
        raise NotImplementedError

    def port_func(self, circuit:Circuit, portno: int, portp: str, portm: str):
        if portno == 1:
            self._port1_func(circuit, portp, portm)
        else:
            # Left open: its voltage is the noise output
            self._output_nets = (portp, portm)

    def _output_nodes(self, simulation: Simulation) -> tuple[str, str|None]:
        """The noise output node pair, as (node, reference node or None for ground)."""
        # A net merged into ground (gnd_at) no longer exists by name
        node_names = set(simulation.circuit.node_names)
        outp, outm = (n if n in node_names else None for n in self._output_nets)
        if outp is None:
            outp, outm = outm, None
        if outp is None:
            raise ValueError(f"{self.name}: both terminals of port 2 are grounded")
        return outp, outm

    def analysis_func(self, simulation: Simulation, bias_ind: int, nodeset: str, opsolve: int):
        raise NotImplementedError

    def get_simulation(self, dut: DUT, model: Model, override_mparams: dict[str,str]={})\
            -> tuple[Simulation, AlterableStructure]:

        circuit, alts, tees, servos, sweep_targets \
            = self._netlisting_helper(dut, model,override_mparams=override_mparams)
        simulation=self._simulation_helper(circuit,tees,servos,sweep_targets,self.analysis_func)
        return simulation, alts


class FlickerTB(OpenOutputNoiseTB[FlickerResult]):
    """Small-signal noise of a biased two-port.

    Port 1 is driven by an ideal voltage source (AC-shorting it, and the input reference for the
    gain); port 2 is left open, and its voltage noise is the output.  See
    :class:`OpenOutputNoiseTB` for the bias of port 2.
    """
    def _port1_func(self, circuit: Circuit, portp: str, portm: str):
        circuit.V('port1', portp, portm, 0)

    def analysis_func(self, simulation: Simulation, bias_ind: int, nodeset: str, opsolve: int):
        simulation.noise(*self._output_nodes(simulation), 'Vport1', frequencies=self._freqs,
                         run=False, analysis_name=f'noise{bias_ind}', nodeset=nodeset, opsolve=opsolve)

    resultant: ClassVar[type[FlickerResult]] = FlickerResult
    def process_raw_simulation_result(self, raw_result: RawResult, dut: DUT) -> FlickerResult:
        import numpy as np
        from compyct.simulation.spar_monkey import VacaskNoiseAnalysis
        data = {}
        freq = self.freq_sweep.to_numpy()
        for indbias, (outer_val, inner_val) in enumerate(self._iter_bias_values()):
            analysis = raw_result[f'noise{indbias}']
            assert isinstance(analysis, VacaskNoiseAnalysis)
            freq = np.asarray(analysis.frequency, dtype=np.float64)
            svout = np.asarray(analysis.onoise, dtype=np.float64)
            gain = np.asarray(analysis.gain, dtype=np.float64)
            # float(): numpy scalars aren't serializable
            data[(float(outer_val), float(inner_val))] = {
                'Svout': svout.copy(), 'gain': gain.copy(), 'Svin': svout/gain}
        return self.resultant(freq=freq, data=data, testbench=self.registry_key(), name=self.name,
                              outer=self.sweep_plan.outer, inner=self.sweep_plan.inner,
                              temp_C=float(self.temp_C))


class XtorVDriveFlickerTB(FlickerTB):
    """Noise of a transistor biased at given gate and drain voltages (sweeps 'gate', 'drain').

    The gate is RF-shorted by port 1; the drain is open at RF (fed through a bias tee) and its
    voltage noise is the output.  ``Svin`` is the gate-referred voltage noise.
    """
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_BIASES = {'g':'gate', 'd':'drain', 's':'gnd', 'b':'gnd'}
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    biases: Mapping[str, str|float]=DEFAULT_BIASES,gnd_at: str = DEFAULT_GND,
                    sweep_plan: SweepPlan = ZeroSweepPlan(),
                    temp_C: float = DEFAULT_TEMP_C):
        if any(k not in biases.values() for k in ('gate', 'drain')):
            raise ValueError("Biases must include 'gate' and 'drain'")
        super().__init__(name=name,freq_sweep=freq_sweep,bias_sweep_plan=sweep_plan,
                         ports=ports,biases=biases,temp_C=temp_C,gnd_at=gnd_at)


class XtorIDriveFlickerTB(XtorIDriveScaleMixin, FlickerTB):
    """Noise of a transistor biased at a given drain current and drain voltage.

    As :class:`XtorVDriveFlickerTB`, but the gate voltage is solved for (within ``vg_bounds``) so
    the drain carries the drain current, as in
    :class:`~compyct.testbenches.spar.IDriveXtorSParTB`.  Sweep names are 'drain_current' and
    'drain' (voltage).
    """
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike, vg_bounds: tuple[float, float],
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    gnd_at: str = DEFAULT_GND, sweep_plan: SweepPlan = ZeroSweepPlan(),
                    normalized_current: bool = False,
                    temp_C: float = DEFAULT_TEMP_C):
        """
        Args:
            vg_bounds: (min, max) gate-source voltage [V].  If the drain current is not reachable
                within these, the operating point fails.
            normalized_current: If True, drain currents are per normalized width [A/m].
        """
        biases = {'g': IDriveConstraint(*vg_bounds, d='drain_current'), 'd': 'drain',
                  's': 'gnd', 'b': 'gnd'}
        self.normalized_current=normalized_current
        super().__init__(name=name, freq_sweep=freq_sweep, bias_sweep_plan=sweep_plan,
                         ports=ports, biases=biases, temp_C=temp_C, gnd_at=gnd_at)


class NoiseFigureResult(Result, kw_only=True):
    freq: NDArrayFloat
    """Frequencies [Hz], shared by all bias points."""
    data: dict[tuple[float,float], dict[str, NDArrayFloat]]
    """``{(outer_val, inner_val): {'NFmin': ..., 'Rn': ..., 'Gopt': ..., 'Bopt': ..., 'N': ...}}``,
    each array indexed by frequency: the minimum noise figure [dB], noise resistance [Ohm],
    optimum source conductance and susceptance [S], and Lange's invariant Rn*Gopt."""
    name: str
    outer: str|None
    inner: str|None
    temp_C: float
    outer_unit: str
    inner_unit: str
    """Units of the outer and inner sweep values, e.g. 'V', 'A' or 'A/m'."""


class NoiseFigureTB(OpenOutputNoiseTB[NoiseFigureResult]):
    """Noise parameters of a biased two-port, with port 1 as the input and port 2 as the output.

    VACASK's noise analysis gives only the output noise and the gain from one source, so port 1
    has a voltage source behind a switchable noiseless impedance, plus a current source; the
    testbench switches between source impedances 0, infinity, Z0 and jZ0 (with the inductance set
    per frequency), and computes the noise parameters from the four source-referred noise PSDs.
    A fifth run, at Z0 + jZ0, checks the extraction.  See docs/source/noise_math.md.

    Port 2 is left open; see :class:`OpenOutputNoiseTB` for its bias.
    """
    CHECK_RTOL: ClassVar[float] = 1e-6
    """Relative tolerance of the Z0 + jZ0 check; past it, processing the result warns."""

    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]],
                    biases: Mapping[str, str|float|IDriveConstraint],
                    bias_sweep_plan: SweepPlan = ZeroSweepPlan(), gnd_at:str|None = 'port1m',
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0,
                    embedding: Embedding = NilEmbedding()):
        """
        Args:
            Z0: The resistance and reactance of the source impedances used for the extraction
                [Ohm].  Any value gives the same noise parameters; values near the two-port's
                noise impedance condition the extraction best.
        """
        super().__init__(name=name, freq_sweep=freq_sweep, ports=ports, biases=biases,
                         bias_sweep_plan=bias_sweep_plan, gnd_at=gnd_at, temp_C=temp_C,
                         embedding=embedding)
        self.Z0 = Z0

    @cached_property
    def _r(self) -> float:
        """The source resistance, as written into the netlist (alters keep 6 digits)."""
        from InSpice.Spice.Spectre import format_spectre_value
        return float(format_spectre_value(self.Z0))

    @cached_property
    def _ls(self) -> list[float]:
        """Per-frequency source inductances for reactance Z0, as written into the netlist."""
        import numpy as np
        from InSpice.Spice.Spectre import format_spectre_value
        return [float(format_spectre_value(self.Z0/(2*np.pi*f))) for f in self._freqs]

    def _port1_func(self, circuit: Circuit, portp: str, portm: str):
        from compyct.testbenches.bench_components import get_source_impedance_model
        circuit.V('port1', 'port1l', portm, 0)
        get_source_impedance_model().add_to_circuit(circuit=circuit, name='zport1', iparams={},
                                                    netmap={'p': 'port1l', 'n': portp})
        circuit.I('port1', portm, portp, 0)

    def analysis_func(self, simulation: Simulation, bias_ind: int, nodeset: str, opsolve: int):
        out = self._output_nodes(simulation)
        kw: dict[str,Any] = dict(run=False, nodeset=nodeset, opsolve=opsolve)
        b = bias_ind
        simulation.alter_instance('zport1', mode=0, r=0, l=0)
        simulation.noise(*out, 'Vport1', frequencies=self._freqs, analysis_name=f'nf{b}_short', **kw)
        simulation.alter_instance('zport1', mode=1)
        simulation.noise(*out, 'Iport1', frequencies=self._freqs, analysis_name=f'nf{b}_open', **kw)
        simulation.alter_instance('zport1', mode=0, r=self._r)
        simulation.noise(*out, 'Vport1', frequencies=self._freqs, analysis_name=f'nf{b}_r', **kw)
        for k, (f, l) in enumerate(zip(self._freqs, self._ls)):
            simulation.alter_instance('zport1', r=0, l=l)
            simulation.noise(*out, 'Vport1', frequencies=[f], analysis_name=f'nf{b}_x{k}', **kw)
            simulation.alter_instance('zport1', r=self._r)
            simulation.noise(*out, 'Vport1', frequencies=[f], analysis_name=f'nf{b}_rx{k}', **kw)
        # Back to a short, so every operating point (and any rerun) starts the same way
        simulation.alter_instance('zport1', r=0, l=0)

    resultant: ClassVar[type[NoiseFigureResult]] = NoiseFigureResult
    def process_raw_simulation_result(self, raw_result: RawResult, dut: DUT) -> NoiseFigureResult:
        import warnings
        import numpy as np
        from compyct.simulation.spar_monkey import VacaskNoiseAnalysis
        from compyct.util.noise_util import (abcd_noise_from_source_impedances,
                                             noise_params_from_abcd_noise, source_referred_psd)
        def referred(name: str) -> NDArrayFloat:
            analysis = raw_result[name]
            assert isinstance(analysis, VacaskNoiseAnalysis)
            return np.asarray(analysis.onoise, dtype=np.float64)/np.asarray(analysis.gain, dtype=np.float64)
        freq = self._freqs
        x = 2*np.pi*freq*np.asarray(self._ls)
        data = {}
        for b, (outer_val, inner_val) in enumerate(self._iter_bias_values()):
            freq = np.asarray(raw_result[f'nf{b}_short'].frequency, dtype=np.float64) # type: ignore
            S_x = np.concatenate([referred(f'nf{b}_x{k}') for k in range(len(x))])
            S_rx = np.concatenate([referred(f'nf{b}_rx{k}') for k in range(len(x))])
            Sv, Si, C = abcd_noise_from_source_impedances(
                referred(f'nf{b}_short'), referred(f'nf{b}_open'), referred(f'nf{b}_r'), self._r, S_x, x)
            err = np.max(np.abs(source_referred_psd(Sv, Si, C, self._r + 1j*x)/S_rx - 1))
            if not err <= self.CHECK_RTOL:
                warnings.warn(f"{self.name}: noise parameters at bias {(outer_val, inner_val)} fail "
                              f"the Z0+jZ0 check, relative error {err:.3g}")
            # float(): numpy scalars aren't serializable
            data[(float(outer_val), float(inner_val))] = noise_params_from_abcd_noise(Sv, Si, C)
        return self._make_result(freq, data)

    NOISE_PARAMS: ClassVar[tuple[str, ...]] = ('NFmin', 'Rn', 'Gopt', 'Bopt', 'N')
    """The fields of each bias point's data, see :class:`NoiseFigureResult`."""

    def _make_result(self, freq: NDArrayFloat, data: dict[tuple[float,float], dict[str, NDArrayFloat]])\
            -> NoiseFigureResult:
        return self.resultant(freq=freq, data=data, testbench=self.registry_key(), name=self.name,
                              outer=self.sweep_plan.outer, inner=self.sweep_plan.inner,
                              outer_unit=self.sweep_unit(self.sweep_plan.outer),
                              inner_unit=self.sweep_unit(self.sweep_plan.inner),
                              temp_C=float(self.temp_C))

    def empty_result(self) -> NoiseFigureResult:
        import numpy as np
        freq = np.asarray(self._freqs, dtype=np.float64)
        data = {(float(o), float(i)): {k: np.full(len(freq), np.nan) for k in self.NOISE_PARAMS}
                for o, i in self._iter_bias_values()}
        return self._make_result(freq, data)

    PLOT_NAMES: ClassVar[tuple[str, ...]] = ('NFmin', 'Rn', 'GammaOpt')
    """NFmin and Rn versus frequency, and GammaOpt on a Smith chart."""

    @staticmethod
    def _plot_outer_val(result: NoiseFigureResult, outer_val: float|None) -> float:
        """The outer sweep value present in the result closest to outer_val, or the largest."""
        outers = sorted({o for (o, _) in result.data})
        if outer_val is None:
            return outers[-1]
        return min(outers, key=lambda o: abs(o - outer_val))

    @classmethod
    def plot_mpl_setup_axes(cls, axes: Mapping[str, Axes], template: NoiseFigureResult,
                            outer_val: float|None = None, Z0: float = 50.0) -> None:
        from matplotlib.ticker import EngFormatter
        from skrf.plotting import smith
        fmt_outer = EngFormatter(unit=template.outer_unit, sep=' ')
        title = f'{template.name}, {template.outer} = {fmt_outer(cls._plot_outer_val(template, outer_val))}'
        for pname, ax in axes.items():
            if pname == 'GammaOpt':
                smith(ax=ax, draw_labels=True)
                ax.set_autoscale_on(False)
                ax.set_title(title)
                ax.text(.02, .02, r'$\Gamma_\mathrm{opt}$', transform=ax.transAxes,
                        ha='left', va='bottom', fontsize='large')
            else:
                ax.set_xscale('log')
                ax.set_xlabel('Frequency [Hz]')
                ax.set_ylabel({'NFmin': 'NFmin [dB]', 'Rn': 'Rn [Ohm]'}[pname])
                ax.set_title(title)

    @classmethod
    def plot_mpl_series(cls, result: NoiseFigureResult, outer_val: float|None = None,
                        Z0: float = 50.0) -> Iterable[PlotSeries]:
        """At one outer sweep value, one curve per inner sweep value.

        Args:
            outer_val: The outer sweep value to plot (the closest one present); None for the
                largest.
            Z0: Reference impedance of GammaOpt [Ohm].
        """
        import numpy as np
        from matplotlib.ticker import EngFormatter
        from compyct.definitions.plotting import PlotSeries
        outer_val = cls._plot_outer_val(result, outer_val)
        fmt_inner = EngFormatter(unit=result.inner_unit, sep=' ')
        for (o, i), d in sorted(result.data.items()):
            if o != outer_val:
                continue
            label = f'{result.inner} = {fmt_inner(i)}'
            yield PlotSeries('NFmin', i, result.freq, d['NFmin'], label)
            yield PlotSeries('Rn', i, result.freq, d['Rn'], label)
            yopt_norm = (d['Gopt'] + 1j*d['Bopt'])*Z0
            with np.errstate(invalid='ignore'):  # NaN data, e.g. from empty_result()
                gamma = (1 - yopt_norm)/(1 + yopt_norm)
            yield PlotSeries('GammaOpt', i, gamma.real, gamma.imag, label)


class XtorVDriveNoiseFigureTB(NoiseFigureTB):
    """Noise parameters of a transistor biased at given gate and drain voltages (sweeps 'gate',
    'drain'), with the gate as input and the drain as output."""
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_BIASES = {'g':'gate', 'd':'drain', 's':'gnd', 'b':'gnd'}
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike,
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    biases: Mapping[str, str|float]=DEFAULT_BIASES,gnd_at: str = DEFAULT_GND,
                    sweep_plan: SweepPlan = ZeroSweepPlan(),
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        if any(k not in biases.values() for k in ('gate', 'drain')):
            raise ValueError("Biases must include 'gate' and 'drain'")
        super().__init__(name=name,freq_sweep=freq_sweep,bias_sweep_plan=sweep_plan,
                         ports=ports,biases=biases,temp_C=temp_C,gnd_at=gnd_at,Z0=Z0)


class XtorIDriveNoiseFigureTB(XtorIDriveScaleMixin, NoiseFigureTB):
    """Noise parameters of a transistor biased at a given drain current and drain voltage.

    As :class:`XtorVDriveNoiseFigureTB`, but the gate voltage is solved for (within
    ``vg_bounds``) so the drain carries the drain current, as in
    :class:`~compyct.testbenches.spar.IDriveXtorSParTB`.  Sweep names are 'drain_current' and
    'drain' (voltage).
    """
    DEFAULT_PORTS = (('g','s'), ('d','s'))
    DEFAULT_GND = 's'
    def __init__(self, name:str, freq_sweep: Sweep1DLike, vg_bounds: tuple[float, float],
                    ports: tuple[tuple[str,str], tuple[str,str]]=DEFAULT_PORTS,
                    gnd_at: str = DEFAULT_GND, sweep_plan: SweepPlan = ZeroSweepPlan(),
                    normalized_current: bool = False,
                    temp_C: float = DEFAULT_TEMP_C, Z0: float = 50.0):
        """
        Args:
            vg_bounds: (min, max) gate-source voltage [V].  If the drain current is not reachable
                within these, the operating point fails.
            normalized_current: If True, drain currents are per normalized width [A/m].
        """
        biases = {'g': IDriveConstraint(*vg_bounds, d='drain_current'), 'd': 'drain',
                  's': 'gnd', 'b': 'gnd'}
        self.normalized_current=normalized_current
        super().__init__(name=name, freq_sweep=freq_sweep, bias_sweep_plan=sweep_plan,
                         ports=ports, biases=biases, temp_C=temp_C, gnd_at=gnd_at, Z0=Z0)

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    from compyct.testbenches.noise import XtorIDriveNoiseFigureTB
    from compyct.definitions.sweep import RectangularSweepPlan
    from compyct.definitions.testbench import XtorDUT
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    txmod = get_trivial_xtor_model()
    dut=XtorDUT({'l':2e-6, 'w': 100e-6},ref=txmod)
    tb = XtorVDriveFlickerTB(name="test", freq_sweep=Sweep1D([1e3, 1e6]),
                             sweep_plan=RectangularSweepPlan(slice(0,1,.5),[1],names=('gate','drain'),),)
    print(tb.get_simulation(dut,txmod)[0])
    print(tb.run_isolated_sim(dut,txmod))

    tb = XtorIDriveFlickerTB(name="test_idrive", freq_sweep=Sweep1D([1e3, 1e6]), vg_bounds=(-.5, 1.5),
                             sweep_plan=RectangularSweepPlan({'start': 1, 'stop': 100, 'nump': 3}, [1],
                                                             names=('drain_current', 'drain')),
                             normalized_current=True)
    print(tb.get_simulation(dut,txmod)[0])
    print(tb.run_isolated_sim(dut,txmod))

    # Noise parameters, biased at a drain current, against the analytical model
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    nf_patch = {'rg': 40.0, 'fnscale': 1e-14,'cgd0': 10e-15, 'gamma': 1.0}
    tb_nf = XtorIDriveNoiseFigureTB(name="nf_idrive", freq_sweep=Sweep1D(slice(4e9,1e11,3e9)),
                                    vg_bounds=(-.5, 1.5),
                                    sweep_plan=RectangularSweepPlan([5,10,25,],
                                            [.5, 1], names=('drain_current','drain')),
                                    normalized_current=True)
    nf_sim = tb_nf.run_isolated_sim(dut, txmod, override_mparams=nf_patch)
    nf_ana = TrivialXtor(txmod.param_schema.mpp_(**dict(dut.iparams)).filled() | nf_patch)\
        .eval_testbench(tb_nf)
    XtorIDriveNoiseFigureTB.quickplot_mpl(result_main=nf_sim, result_ref=nf_ana)

    import matplotlib.pyplot as plt; plt.show()
