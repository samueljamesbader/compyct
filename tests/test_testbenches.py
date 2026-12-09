"""Check testbenches by simulating trivial_xtor and comparing against its analytical model."""
import os

import numpy as np
import pytest

from compyct.definitions.sweep import RectangularSweepPlan
from compyct.definitions.testbench import Result, XtorDUT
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
