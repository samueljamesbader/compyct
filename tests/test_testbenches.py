"""Check testbenches by simulating trivial_xtor and comparing against its analytical model."""
from typing import cast
import os

import numpy as np
import pytest

from compyct.definitions.sweep import RectangularSweepPlan, SweepPlan
from compyct.definitions.testbench import Result, XtorDUT, XtorModel
from compyct.testbenches.dc_iv import DCIdVd, DCIdVg, DCSweepTBResult

# Environment (incl. .env) is loaded by the repo-root conftest.py
if 'COMPYCT_OPENVAF_CMD' not in os.environ:
    pytest.skip("COMPYCT_OPENVAF_CMD not set; cannot compile trivial_xtor", allow_module_level=True)


@pytest.fixture(scope="module")
def txmod():
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    return get_trivial_xtor_model()

@pytest.fixture(scope="module")
def dut(txmod):
    return XtorDUT({'l': 2e-6}, ref=txmod)

@pytest.fixture(scope="module")
def analytic(txmod, dut):
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    return TrivialXtor(txmod.param_schema.mpp_(**dict(dut.iparams)).filled())


RTOL = 1e-3
"""Relative tolerance, comparable to the simulator's reltol."""
ABSTOL_A = 2e-12
"""Absolute current tolerance [A], a small multiple of the simulator's abstol;
matters in deep subthreshold where currents are ~1e-10 A."""

def assert_results_match(sim: DCSweepTBResult, ana: DCSweepTBResult, width: float):
    """Simulated and analytical results agree, to within simulator tolerances."""
    for field in ('testbench', 'name', 'sign', 'inner', 'outer', 'temp_C'):
        assert getattr(sim, field) == getattr(ana, field), field
    assert sim.data.keys() == ana.data.keys()
    for outer_val in sim.data:
        s, a = sim.data[outer_val], ana.data[outer_val]
        assert s.keys() == a.keys()
        for key in s:
            if key.startswith('V_'):    atol = 1e-12
            elif '/W [A/m]' in key:     atol = ABSTOL_A / width
            else:                       atol = ABSTOL_A
            np.testing.assert_allclose(s[key], a[key], rtol=RTOL, atol=atol,
                                       err_msg=f"outer={outer_val}, {key}")


IDVG_PLAN = RectangularSweepPlan(slice(0, 1, .1), [.05, 1])
IDVD_PLAN = RectangularSweepPlan(slice(0, 1, .1), [0, .5, 1])

DC_TESTBENCHES = {
    'idvg_n': lambda temp_C: DCIdVg("IdVg", IDVG_PLAN, temp_C=temp_C),
    'idvg_p': lambda temp_C: DCIdVg("IdVg", IDVG_PLAN, pol='p', temp_C=temp_C),
    'idvd_n': lambda temp_C: DCIdVd("IdVd", IDVD_PLAN, temp_C=temp_C),
    'idvg_fixed_bias': lambda temp_C: DCIdVg(
        "IdVg", IDVG_PLAN, temp_C=temp_C,
        biases={'g': 'gate', 'd': 'drain', 's': .1, 'b': .1}),
}

@pytest.mark.parametrize("temp_C", [27, -40, 85])
@pytest.mark.parametrize("tbkey", DC_TESTBENCHES)
def test_dc_sweep_matches_analytic(txmod, dut, analytic, tbkey, temp_C):
    tb = DC_TESTBENCHES[tbkey](temp_C)
    sim = tb.run_isolated_sim(dut, txmod)
    assert sim.temp_C == temp_C
    assert_results_match(sim, analytic.eval_testbench(tb), dut.norm_width())


def test_dc_sweep_default_temp(txmod, dut, analytic):
    from compyct.util.numbers import DEFAULT_TEMP_C
    tb = DCIdVg("IdVg", IDVG_PLAN)
    sim = tb.run_isolated_sim(dut, txmod)
    assert sim.temp_C == DEFAULT_TEMP_C
    assert_results_match(sim, analytic.eval_testbench(tb), dut.norm_width())


def test_dc_sweep_temperature_dependence(txmod, dut):
    """Subthreshold current rises with temperature."""
    i_off = [DCIdVg("IdVg", IDVG_PLAN, temp_C=t).run_isolated_sim(dut, txmod).data[1.0]['I_D [A]'][0]
             for t in (-40, 27, 85)]
    assert 0 < i_off[0] < i_off[1] < i_off[2]


def test_dc_sweep_repeater_alter(txmod, dut, analytic):
    """Altering an instance parameter through the repeater matches the analytical model."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = DCIdVd("IdVd", IDVD_PLAN)
    repeater = tb.get_repeater(dut, txmod)
    assert_results_match(repeater.run_analyses(), analytic.eval_testbench(tb), dut.norm_width())

    repeater.alter_addressed(l=50e-6)
    altered = TrivialXtor(analytic.patch | {'l': 50e-6})
    assert_results_match(repeater.run_analyses(), altered.eval_testbench(tb), dut.norm_width())


def test_dc_sweep_result_roundtrip(tmp_path, txmod, dut):
    sim = DCIdVg("IdVg", IDVG_PLAN, temp_C=85).run_isolated_sim(dut, txmod)
    path = tmp_path / "idvg.msgpack"
    sim.save(path)
    out = Result.load(path)
    assert type(out) is DCSweepTBResult
    assert out.temp_C == 85
    for outer_val in sim.data:
        for key in sim.data[outer_val]:
            np.testing.assert_array_equal(out.data[outer_val][key], sim.data[outer_val][key])


SPAR_PLAN = RectangularSweepPlan(slice(0, 1, .25), [.1, .5, 1], names=('gate', 'drain'))

def make_spar_tb():
    from compyct.testbenches.spar import VDriveXtorSParTB
    return VDriveXtorSParTB("SPar", freq_sweep=[1e8, 1e9, 1e10], sweep_plan=SPAR_PLAN)

def assert_spar_match(sim, ana):
    """Simulated and analytical S-parameters agree, to within simulator tolerances."""
    from compyct.testbenches.spar import SParResult
    assert type(sim) is type(ana) is SParResult
    for field in ('testbench', 'name', 'inner', 'outer', 'temp_C', 'Z0'):
        assert getattr(sim, field) == getattr(ana, field), field
    np.testing.assert_allclose(sim.freq, ana.freq)
    assert sim.data.keys() == ana.data.keys()
    for bias in sim.data:
        s, a = sim.data[bias], ana.data[bias]
        assert s.keys() == a.keys()
        for key in s:
            np.testing.assert_allclose(s[key], a[key], rtol=RTOL, atol=1e-9,
                                       err_msg=f"(VD,VG)={bias}, {key}")

def test_spar_matches_analytic(txmod, dut, analytic):
    """Small-signal S-parameters over a grid of (VG, VD) match the analytical high-frequency model."""
    tb = make_spar_tb()
    assert_spar_match(tb.run_isolated_sim(dut, txmod), analytic.eval_testbench(tb))


def test_spar_repeater_alter(txmod, dut, analytic):
    """Altering an instance parameter through the repeater matches the analytical model."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_spar_tb()
    repeater = tb.get_repeater(dut, txmod)
    assert_spar_match(repeater.run_analyses(), analytic.eval_testbench(tb))

    repeater.alter_addressed(l=50e-6)
    altered = TrivialXtor(analytic.patch | {'l': 50e-6})
    assert_spar_match(repeater.run_analyses(), altered.eval_testbench(tb))

    # Re-running restores mode=0 on the bias tees before each operating point
    repeater.alter_addressed(l=2e-6)
    assert_spar_match(repeater.run_analyses(), analytic.eval_testbench(tb))


def test_spar_cgd_internal_vs_external(txmod, dut, analytic):
    """A g-d capacitance gives the same S-parameters whether it is the model's own cgd0,
    or an external capacitor added by a ShuntEmbedding in a subcircuit wrapper."""
    from compyct.definitions.param_schema import ParamDef, ParamPlace
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    from compyct.model.embeddings import ShuntEmbedding
    from compyct.model.subcircuit_model import SimplifierSubCircuitModel
    tb = make_spar_tb()
    def ana(cgd0): return TrivialXtor(analytic.patch | {'cgd0': cgd0}).eval_testbench(tb)

    # Bare trivial_xtor, without and with cgd0
    sim_0 = tb.run_isolated_sim(dut, txmod, override_mparams={'cgd0': 0.0})
    assert_spar_match(sim_0, ana(0.0))
    sim_1f = tb.run_isolated_sim(dut, txmod, override_mparams={'cgd0': 1e-15})
    assert_spar_match(sim_1f, ana(1e-15))
    for bias in sim_0.data:
        for key in ('S11', 'S12', 'S21', 'S22'):
            assert np.max(np.abs(sim_1f.data[bias][key] - sim_0.data[bias][key])) > 1e-4, \
                f"cgd0 had no effect on {key} at (VD,VG)={bias}"

    # trivial_xtor with cgd0=0, wrapped with an external 1fF g-d capacitor
    wrapped = cast(XtorModel,SimplifierSubCircuitModel(core_model=txmod,
        new_params={'cgdext': ParamDef(default=1e-15, place=ParamPlace.MODEL, dtype=float,
                                       units='F', description="External g-d capacitance")},
        transformations={}, embedding=ShuntEmbedding({('g', 'd'): ('Cgdext', 'cgdext')}),
        ps_kwargs={'norm_width_expr': 'w'}))
    wdut = XtorDUT(dict(dut.iparams), ref=wrapped)
    repeater = tb.get_repeater(wdut, wrapped, override_mparams={'cgd0': 0.0})
    assert_spar_match(repeater.run_analyses(), ana(1e-15))

    # Alter the internal and external capacitances separately: the total is what matters
    repeater.alter_addressed(cgd0=2e-15)
    assert_spar_match(repeater.run_analyses(), ana(3e-15))
    repeater.alter_addressed(cgdext=.5e-15)
    assert_spar_match(repeater.run_analyses(), ana(2.5e-15))


IDRIVE_PLAN = RectangularSweepPlan({'start': 1e-6, 'stop': 1e-4, 'nump': 3}, [.5, 1],
                                   names=('drain_current', 'drain'))
VG_BOUNDS = (-.5, 1.5)

def _one_point(inner_name: str, inner_val: float, vd: float):
    """Sweep plan with a single (VD, inner) point."""
    from compyct.definitions.sweep import RaggedSweepPlan, Sweep1D
    return RaggedSweepPlan({vd: Sweep1D([inner_val])}, names=(inner_name, 'drain'))

def make_idrive_tb(plan: SweepPlan = IDRIVE_PLAN, normalized_current=False):
    from compyct.testbenches.spar import IDriveXtorSParTB
    return IDriveXtorSParTB("SParI", freq_sweep=[1e8, 1e9, 1e10], vg_bounds=VG_BOUNDS,
                            sweep_plan=plan, normalized_current=normalized_current)


def test_idrive_spar_matches_analytic(txmod, dut, analytic):
    """S-parameters biased at a drain current match the analytical model, which solves for VG."""
    tb = make_idrive_tb()
    assert_spar_match(tb.run_isolated_sim(dut, txmod), analytic.eval_testbench(tb))


def test_idrive_spar_normalized_current(txmod, dut, analytic):
    """Currents per width [A/m] give the same S-parameters as the equivalent absolute currents."""
    W = dut.norm_width()
    plan = RectangularSweepPlan({'start': 1e-6/W, 'stop': 1e-4/W, 'nump': 3}, [.5, 1],
                                names=('drain_current', 'drain'))
    tb = make_idrive_tb(plan, normalized_current=True)
    sim = tb.run_isolated_sim(dut, txmod)
    assert_spar_match(sim, analytic.eval_testbench(tb))
    absolute = make_idrive_tb().run_isolated_sim(dut, txmod)
    for (vd, i_per_w), s in sim.data.items():
        a = next(v for (vd2, i), v in absolute.data.items() if vd2 == vd and np.isclose(i, i_per_w*W))
        for key in s:
            np.testing.assert_allclose(s[key], a[key], rtol=RTOL, atol=1e-9)


def test_idrive_spar_matches_vdrive(txmod, dut, analytic):
    """Driving a drain current gives the same S-parameters as driving the gate voltage that
    produces it (simulation against simulation; the analytical model only supplies VG)."""
    from compyct.testbenches.spar import VDriveXtorSParTB
    vd, i_d = 1.0, 1e-5
    vg = analytic.VG_for_ID(i_d, VD=vd, VS=0, VB=0, T=27 + 273.15)
    one = lambda name, val: _one_point(name, val, vd)
    sim_i = make_idrive_tb(one('drain_current', i_d)).run_isolated_sim(dut, txmod)
    sim_v = VDriveXtorSParTB("SPar", freq_sweep=[1e8, 1e9, 1e10],
                             sweep_plan=one('gate', vg)).run_isolated_sim(dut, txmod)
    (s_i,), (s_v,) = sim_i.data.values(), sim_v.data.values()
    for key in s_i:
        np.testing.assert_allclose(s_i[key], s_v[key], rtol=RTOL, atol=1e-9, err_msg=key)


def test_idrive_spar_unreachable_current_fails(txmod, dut, analytic):
    """A drain current that no gate voltage within vg_bounds can reach fails the simulation,
    rather than converging somewhere with too little current."""
    i_max = float(analytic.ID(1.0, VG_BOUNDS[1], 0, 0, 27 + 273.15))
    plan = _one_point('drain_current', 10*i_max, 1.0)
    with pytest.raises(Exception, match="aborted"):
        make_idrive_tb(plan).run_isolated_sim(dut, txmod)


def test_idrive_spar_repeater_alter(txmod, dut, analytic):
    """Model and instance parameters can be altered and re-run, except, with normalized current,
    the width (the drive current would not follow it)."""
    from compyct.definitions.testbench import UnalterableParameterException
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    for normalized in (False, True):
        W = dut.norm_width() if normalized else 1.0
        plan = RectangularSweepPlan({'start': 1e-6/W, 'stop': 1e-4/W, 'nump': 3}, [.5, 1],
                                    names=('drain_current', 'drain'))
        tb = make_idrive_tb(plan, normalized_current=normalized)
        repeater = tb.get_repeater(dut, txmod)
        assert_spar_match(repeater.run_analyses(), analytic.eval_testbench(tb))

        repeater.alter_addressed(l=3e-6, vt0=.3)
        altered = TrivialXtor(analytic.patch | {'l': 3e-6, 'vt0': .3})
        assert_spar_match(repeater.run_analyses(), altered.eval_testbench(tb))

        if normalized:
            with pytest.raises(UnalterableParameterException):
                repeater.alter_addressed(w=2e-6)
        else:
            repeater.alter_addressed(w=2e-6)
            altered = TrivialXtor(altered.patch | {'w': 2e-6})
            assert_spar_match(repeater.run_analyses(), altered.eval_testbench(tb))


def test_idrive_spar_unknown_sweep():
    """A sweep name that is not one of the biases is an error, not silently ignored."""
    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    txmod = get_trivial_xtor_model()
    tb = make_idrive_tb(RectangularSweepPlan(slice(0, 1, .5), [1], names=('gate', 'drain')))
    with pytest.raises(ValueError, match="not a bias"):
        tb.get_simulation(XtorDUT({'l': 2e-6}, ref=txmod), txmod)


FLICKER_FREQS = [10, 1e2, 1e3, 1e4, 1e6]
"""Spanning the trap corner (1/(2*pi*ttrap) ~ 160 Hz), which the analytical noise model includes."""
FLICKER_PLAN = RectangularSweepPlan(slice(.25, 1, .25), [.1, .5, 1], names=('gate', 'drain'))

def make_flicker_tb(plan: SweepPlan = FLICKER_PLAN):
    from compyct.testbenches.noise import XtorVDriveFlickerTB
    return XtorVDriveFlickerTB("Flicker", freq_sweep=FLICKER_FREQS, sweep_plan=plan)

def make_idrive_flicker_tb(plan: SweepPlan = IDRIVE_PLAN, normalized_current=False):
    from compyct.testbenches.noise import XtorIDriveFlickerTB
    return XtorIDriveFlickerTB("FlickerI", freq_sweep=FLICKER_FREQS, vg_bounds=VG_BOUNDS,
                               sweep_plan=plan, normalized_current=normalized_current)

def assert_flicker_match(sim, ana):
    """Simulated and analytical noise agree, to within simulator tolerances."""
    from compyct.testbenches.noise import FlickerResult
    assert type(sim) is type(ana) is FlickerResult
    for field in ('testbench', 'name', 'inner', 'outer', 'temp_C'):
        assert getattr(sim, field) == getattr(ana, field), field
    np.testing.assert_allclose(sim.freq, ana.freq)
    assert sim.data.keys() == ana.data.keys()
    for bias in sim.data:
        s, a = sim.data[bias], ana.data[bias]
        assert s.keys() == a.keys()
        for key in s:
            np.testing.assert_allclose(s[key], a[key], rtol=RTOL, atol=0,
                                       err_msg=f"{bias}, {key}")

def test_flicker_matches_analytic(txmod, dut, analytic):
    """Drain-voltage noise, gain and gate-referred noise over a grid of (VG, VD) match the
    analytical model, including the traps below their corner frequency.  Well above it,
    Svin = fnscale*VGS/(f*gm^2) + 4kT*gamma/gm: the old framework's LFNoise plus channel
    thermal noise."""
    from scipy.constants import Boltzmann as kb
    tb = make_flicker_tb()
    sim = tb.run_isolated_sim(dut, txmod)
    assert_flicker_match(sim, analytic.eval_testbench(tb))
    # Well above the trap corner, the gate-referred noise is the old LFNoise svg plus thermal
    hf = sim.freq > 1e5
    T = 27 + 273.15
    for (vd, vg), s in sim.data.items():
        gm = analytic.GM(VD=vd, VG=vg, VS=0, VB=0, T=T, traps_move=False)
        np.testing.assert_allclose(s['Svin'][hf],
                                   analytic.patch.f['fnscale']*vg/sim.freq[hf]/gm**2
                                   + 4*kb*T*analytic.patch.f['gamma']/gm,
                                   rtol=RTOL)


def test_flicker_repeater_alter(txmod, dut, analytic):
    """Altering model (fnscale) and instance (l) parameters through the repeater matches the
    analytical model."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_flicker_tb()
    repeater = tb.get_repeater(dut, txmod)
    assert_flicker_match(repeater.run_analyses(), analytic.eval_testbench(tb))

    repeater.alter_addressed(fnscale=.25, l=3e-6)
    altered = TrivialXtor(analytic.patch | {'fnscale': .25, 'l': 3e-6})
    assert_flicker_match(repeater.run_analyses(), altered.eval_testbench(tb))


def test_idrive_flicker_matches_analytic(txmod, dut, analytic):
    """Noise biased at a drain current matches the analytical model, which solves for VG."""
    tb = make_idrive_flicker_tb()
    assert_flicker_match(tb.run_isolated_sim(dut, txmod), analytic.eval_testbench(tb))


def test_idrive_flicker_matches_vdrive(txmod, dut, analytic):
    """Driving a drain current gives the same noise as driving the gate voltage that produces it
    (simulation against simulation; the analytical model only supplies VG)."""
    vd, i_d = 1.0, 1e-5
    vg = analytic.VG_for_ID(i_d, VD=vd, VS=0, VB=0, T=27 + 273.15)
    one = lambda name, val: _one_point(name, val, vd)
    sim_i = make_idrive_flicker_tb(one('drain_current', i_d)).run_isolated_sim(dut, txmod)
    sim_v = make_flicker_tb(one('gate', vg)).run_isolated_sim(dut, txmod)
    (s_i,), (s_v,) = sim_i.data.values(), sim_v.data.values()
    for key in s_i:
        np.testing.assert_allclose(s_i[key], s_v[key], rtol=RTOL, err_msg=key)


def test_flicker_result_roundtrip(tmp_path, txmod, dut):
    sim = make_flicker_tb().run_isolated_sim(dut, txmod)
    path = tmp_path / "flicker.msgpack"
    sim.save(path)
    out = Result.load(path)
    assert type(out) is type(sim)
    np.testing.assert_array_equal(out.freq, sim.freq)
    assert out.data.keys() == sim.data.keys()
    for bias in sim.data:
        for key in sim.data[bias]:
            np.testing.assert_array_equal(out.data[bias][key], sim.data[bias][key])


RG = 1e4
"""A gate resistance [Ohm] large enough to matter well beyond tolerance at the S-parameter
frequencies (the gate is only ~2 fF): rg*w*Cgg ~ 1 at 10 GHz."""

def test_spar_gate_resistance(txmod, dut, analytic):
    """S-parameters with a gate resistance match the analytical extrinsic model, and differ
    noticeably from those without."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_spar_tb()
    sim = tb.run_isolated_sim(dut, txmod, override_mparams={'rg': RG})
    assert_spar_match(sim, TrivialXtor(analytic.patch | {'rg': RG}).eval_testbench(tb))
    # rg matters once the gate has capacitance, i.e. above threshold
    sim_0 = tb.run_isolated_sim(dut, txmod)
    for (vd, vg) in sim.data:
        if vg < .75: continue
        assert np.max(np.abs(sim.data[(vd, vg)]['S11'] - sim_0.data[(vd, vg)]['S11'])) > 5*RTOL, (vd, vg)


def test_idrive_spar_gate_resistance(txmod, dut, analytic):
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_idrive_tb()
    sim = tb.run_isolated_sim(dut, txmod, override_mparams={'rg': RG})
    assert_spar_match(sim, TrivialXtor(analytic.patch | {'rg': RG}).eval_testbench(tb))


def test_flicker_gate_resistance(txmod, dut, analytic):
    """Low-frequency noise with a gate resistance matches the analytical model (where the
    flicker noise dominates)."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_flicker_tb()
    sim = tb.run_isolated_sim(dut, txmod, override_mparams={'rg': RG})
    assert_flicker_match(sim, TrivialXtor(analytic.patch | {'rg': RG}).eval_testbench(tb))


@pytest.mark.parametrize("temp_C", [27, 85])
def test_gate_resistance_thermal_noise(txmod, dut, analytic, temp_C):
    """With negligible drain noise (flicker and channel thermal), at high frequency the
    gate-referred noise is the gate resistance's thermal noise, 4kT*rg."""
    from scipy.constants import Boltzmann as kb
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    from compyct.testbenches.noise import XtorVDriveFlickerTB
    patch = {'rg': RG, 'fnscale': 1e-30, 'gamma': 0.0}
    tb = XtorVDriveFlickerTB("Thermal", freq_sweep=[1e6, 1e8, 1e9, 1e10], temp_C=temp_C,
                             sweep_plan=RectangularSweepPlan(slice(.5, 1, .5), [1], names=('gate', 'drain')))
    sim = tb.run_isolated_sim(dut, txmod, override_mparams=patch)
    assert_flicker_match(sim, TrivialXtor(analytic.patch | patch).eval_testbench(tb))
    for s in sim.data.values():
        np.testing.assert_allclose(s['Svin'][0], 4*kb*(temp_C + 273.15)*RG, rtol=RTOL)


def test_gate_resistance_repeater_alter(txmod, dut, analytic):
    """A nonzero rg can be altered through the repeater."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_spar_tb()
    repeater = tb.get_repeater(dut, txmod, override_mparams={'rg': RG})
    assert_spar_match(repeater.run_analyses(),
                      TrivialXtor(analytic.patch | {'rg': RG}).eval_testbench(tb))
    repeater.alter_addressed(rg=2*RG)
    assert_spar_match(repeater.run_analyses(),
                      TrivialXtor(analytic.patch | {'rg': 2*RG}).eval_testbench(tb))


@pytest.mark.parametrize("tbkind", ['spar', 'flicker'])
@pytest.mark.parametrize("rgs", [(0.0, RG, 0.0), (RG, 0.0, RG)], ids=['0-nz-0', 'nz-0-nz'])
def test_gate_resistance_repeater_alter_across_zero(txmod, dut, analytic, tbkind, rgs):
    """rg can be altered through the repeater to and from 0, where trivial_xtor collapses its
    internal gate node.  Requires the VACASK fix for stale representative nodes after a change
    in node collapsing (scratch/vacask-tracking/vacask-alter-nodecollapse.md); without it, the
    analyses loading the stored operating point fail."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb, assert_match = {'spar': (make_spar_tb(), assert_spar_match),
                        'flicker': (make_flicker_tb(), assert_flicker_match)}[tbkind]
    first, *rest = rgs
    repeater = tb.get_repeater(dut, txmod, override_mparams={'rg': first})
    assert_match(repeater.run_analyses(),
                 TrivialXtor(analytic.patch | {'rg': first}).eval_testbench(tb))
    for rg in rest:
        repeater.alter_addressed(rg=rg)
        assert_match(repeater.run_analyses(),
                     TrivialXtor(analytic.patch | {'rg': rg}).eval_testbench(tb))


@pytest.mark.parametrize("temp_C", [27, 85])
def test_repeater_alter_before_first_run(txmod, dut, analytic, temp_C):
    """Model and instance parameters can be altered before the repeater has run, and the
    testbench's options (temperature) still apply."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = DCIdVd("IdVd", IDVD_PLAN, temp_C=temp_C)
    repeater = tb.get_repeater(dut, txmod)
    repeater.alter_addressed(vt0=.3, l=3e-6)
    altered = TrivialXtor(analytic.patch | {'vt0': .3, 'l': 3e-6})
    assert_results_match(repeater.run_analyses(), altered.eval_testbench(tb), dut.norm_width())


NF_FREQS = [1e6, 1e8, 1e9, 1e10]
NF_PLAN = RectangularSweepPlan(slice(.5, 1, .5), [.5, 1], names=('gate', 'drain'))
NF_PATCH = {'rg': 1e4, 'fnscale': 1e-16, 'gamma': 1.0}
"""Comparable rg thermal and drain noise over much of NF_FREQS.
With either zeroed the noise parameters are degenerate (Gopt -> 0, see docs/source/noise_math.md).
The channel thermal noise overtakes the flicker within NF_FREQS, so both drain noises count."""

def make_nf_tb(plan: SweepPlan = NF_PLAN, **kwargs):
    from compyct.testbenches.noise import XtorVDriveNoiseFigureTB
    return XtorVDriveNoiseFigureTB("NF", freq_sweep=NF_FREQS, sweep_plan=plan, **kwargs)

def run_checked(run):
    """Run a simulation, failing on any warning (e.g. a failed Z0+jZ0 extraction check)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run()

def assert_nf_match(sim, ana, atol: dict[str, float] = {}):
    """Simulated and analytical noise parameters agree, to within simulator tolerances."""
    from compyct.testbenches.noise import NoiseFigureResult
    assert type(sim) is type(ana) is NoiseFigureResult
    for field in ('testbench', 'name', 'inner', 'outer', 'temp_C'):
        assert getattr(sim, field) == getattr(ana, field), field
    np.testing.assert_allclose(sim.freq, ana.freq)
    assert sim.data.keys() == ana.data.keys()
    for bias in sim.data:
        s, a = sim.data[bias], ana.data[bias]
        assert s.keys() == a.keys() == {'NFmin', 'Rn', 'Gopt', 'Bopt', 'N'}
        for key in s:
            np.testing.assert_allclose(s[key], a[key], rtol=RTOL, atol=atol.get(key, 0),
                                       err_msg=f"{bias}, {key}")


def test_nf_analytic_noise_params(analytic):
    """The analytical noise parameters reproduce the noise factor computed directly from the
    circuit (no simulation): the source (at T0) drives the internal gate through Zs + rg, the
    drain is open, and the noise is rg's thermal noise plus the drain current noise."""
    from scipy.constants import Boltzmann as kb
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    from compyct.util.noise_util import T0, noise_params_from_abcd_noise
    ana = TrivialXtor(analytic.patch | NF_PATCH)
    kw = dict(VD=1.0, VG=.75, VS=0, VB=0, T=300.0)
    w = 2*np.pi*np.array(NF_FREQS)
    y11, y12, y21, y22 = ana.Y_int(w, H=ana.H_trap(w), **kw)
    rg = ana.patch.f['rg']
    sid = ana.S_ID(w, **kw)
    p = noise_params_from_abcd_noise(*ana.abcd_noise(w, **kw))
    Yopt = p['Gopt'] + 1j*p['Bopt']

    def F(Ys):
        """Noise factor with source admittance Ys, from the circuit equations
        (vs - v1)/(1/Ys + rg) = y11 v1 + y12 v2 and 0 = y21 v1 + y22 v2 + i_d."""
        Yt = 1/(1/Ys + rg)
        det = (y11 + Yt)*y22 - y12*y21
        v2_per_vs = -y21*Yt/det          # also the transfer of rg's noise, in series with vs
        v2_per_id = -(y11 + Yt)/det
        noise = np.abs(v2_per_vs)**2*4*kb*kw['T']*rg + np.abs(v2_per_id)**2*sid
        return 1 + noise/(np.abs(v2_per_vs)**2*4*kb*T0*np.real(1/Ys))

    np.testing.assert_allclose(10*np.log10(F(Yopt)), p['NFmin'], rtol=1e-9)
    G, B = p['Gopt'], p['Bopt']
    for Ys in (1/50, 1/50 + 1j/50, 1.3*G + 1j*B, .7*G + 1j*(B + G)):
        np.testing.assert_allclose(F(Ys), 10**(p['NFmin']/10) + p['Rn']/np.real(Ys)*np.abs(Ys - Yopt)**2,
                                   rtol=1e-9)
        assert np.all(F(Ys) > 10**(p['NFmin']/10))


def test_nf_matches_analytic(txmod, dut, analytic):
    """Noise parameters over a grid of (VG, VD) match the analytical model."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_nf_tb()
    sim = run_checked(lambda: tb.run_isolated_sim(dut, txmod, override_mparams=NF_PATCH))
    assert_nf_match(sim, TrivialXtor(analytic.patch | NF_PATCH).eval_testbench(tb))


def test_nf_independent_of_Z0(txmod, dut):
    """The extraction's source impedances don't affect the noise parameters."""
    sims = [run_checked(lambda: make_nf_tb(Z0=Z0).run_isolated_sim(dut, txmod, override_mparams=NF_PATCH))
            for Z0 in (50., 3e3)]
    for bias in sims[0].data:
        for key in sims[0].data[bias]:
            np.testing.assert_allclose(sims[1].data[bias][key], sims[0].data[bias][key],
                                       rtol=1e-6, err_msg=f"{bias}, {key}")


def test_nf_repeater_alter(txmod, dut, analytic):
    """Altering parameters through the repeater, and rerunning, matches the analytical model."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    tb = make_nf_tb()
    repeater = tb.get_repeater(dut, txmod, override_mparams=NF_PATCH)
    assert_nf_match(run_checked(repeater.run_analyses),
                    TrivialXtor(analytic.patch | NF_PATCH).eval_testbench(tb))
    repeater.alter_addressed(rg=3e3, l=3e-6)
    altered = TrivialXtor(analytic.patch | NF_PATCH | {'rg': 3e3, 'l': 3e-6})
    assert_nf_match(run_checked(repeater.run_analyses), altered.eval_testbench(tb))


def test_idrive_nf_matches_analytic(txmod, dut, analytic):
    """Noise parameters biased at a drain current match the analytical model, which solves for VG."""
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    from compyct.testbenches.noise import XtorIDriveNoiseFigureTB
    tb = XtorIDriveNoiseFigureTB("NFI", freq_sweep=NF_FREQS, vg_bounds=VG_BOUNDS, sweep_plan=IDRIVE_PLAN)
    sim = run_checked(lambda: tb.run_isolated_sim(dut, txmod, override_mparams=NF_PATCH))
    assert_nf_match(sim, TrivialXtor(analytic.patch | NF_PATCH).eval_testbench(tb))


@pytest.mark.parametrize("A", [1.5, 2.0, 10.0])
def test_nf_attenuator(A):
    """A matched resistive T-pad at T0 has Fmin = its power loss A^2 at Yopt = 1/Z0 (it is a
    passive network at T0, so F = 1/available gain), and, from its shorted-input noise,
    Rn = R1 + R1^2/RG + R1 (1 + R1/RG)^2, with R1 the arm and RG the leg resistance."""
    from compyct.examples.lumped_examples import tpad_resistor_attenuator
    from compyct.testbenches.noise import NoiseFigureTB
    from compyct.util.noise_util import T0
    Z0 = 50.0
    tb = NoiseFigureTB("NFatt", freq_sweep=[1e6, 1e9, 1e11], ports=(('s1', 'g'), ('s2', 'g')),
                       biases={}, temp_C=T0 - 273.15)
    sim = run_checked(lambda: tb.run_isolated_sim(tpad_resistor_attenuator.get_dut({'A': A, 'Z0': Z0}),
                                                  tpad_resistor_attenuator))
    R1, RG = Z0*(A - 1)/(A + 1), Z0*2*A/((A + 1)*(A - 1))
    Rn = R1 + R1**2/RG + R1*(1 + R1/RG)**2
    (s,) = sim.data.values()
    np.testing.assert_allclose(s['NFmin'], 10*np.log10(A**2), rtol=RTOL)
    np.testing.assert_allclose(s['Gopt'], 1/Z0, rtol=RTOL)
    np.testing.assert_allclose(s['Bopt'], 0, atol=RTOL/Z0)
    np.testing.assert_allclose(s['Rn'], Rn, rtol=RTOL)
    np.testing.assert_allclose(s['N'], Rn/Z0, rtol=RTOL)


def test_nf_result_roundtrip(tmp_path, txmod, dut):
    sim = run_checked(lambda: make_nf_tb().run_isolated_sim(dut, txmod, override_mparams=NF_PATCH))
    path = tmp_path / "nf.msgpack"
    sim.save(path)
    out = Result.load(path)
    assert type(out) is type(sim)
    np.testing.assert_array_equal(out.freq, sim.freq)
    assert out.data.keys() == sim.data.keys()
    for bias in sim.data:
        for key in sim.data[bias]:
            np.testing.assert_array_equal(out.data[bias][key], sim.data[bias][key])
