"""Check PlotUpdaterMPL (on a toy testbench), testbenches' empty_result(), and that the real
testbenches' plots draw."""
import os
from typing import Any, ClassVar

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import msgspec
import numpy as np
import pytest

from compyct.definitions.plotting import MAIN, REF, PlotSeries, PlotUpdaterMPL
from compyct.definitions.sweep import RectangularSweepPlan
from compyct.definitions.testbench import Result, XtorDUT
# Aliased, so pytest doesn't try to collect it as a test class
from compyct.definitions.testbench import TestBench as BaseTestBench


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


# --- PlotUpdaterMPL, on a toy testbench ---

class ToyResult(Result, kw_only=True):
    data: dict[str, dict[str, Any]]
    """``{key: {'x': ..., 'y': ...}}``"""


class ToyTB(BaseTestBench[ToyResult]):
    """Plots 'free' and 'fixed' each show every key's y versus x (times the 'scale' option on
    'free'); 'fixed' has its limits fixed at (0, 1) by its setup."""
    PLOT_NAMES: ClassVar[tuple[str, ...]] = ('free', 'fixed')
    resultant: ClassVar[type[ToyResult]] = ToyResult

    @classmethod
    def plot_mpl_setup_axes(cls, axes, template, scale: float = 1.0):
        if 'fixed' in axes:
            axes['fixed'].set_xlim(0, 1)
            axes['fixed'].set_ylim(0, 1)
            axes['fixed'].set_autoscale_on(False)

    @classmethod
    def plot_mpl_series(cls, result, scale: float = 1.0):
        for k, d in result.data.items():
            yield PlotSeries('free', k, d['x'], scale*np.asarray(d['y']), f'free {k}')
            yield PlotSeries('fixed', k, d['x'], d['y'], f'fixed {k}')


def toy(ys: dict[str, list[float]]) -> ToyResult:
    return ToyResult(data={k: {'x': np.arange(len(y), dtype=float), 'y': np.asarray(y, dtype=float)}
                           for k, y in ys.items()},
                     testbench=ToyTB.registry_key())

TEMPLATE = toy({'k1': [np.nan]*3, 'k2': [np.nan]*3})

def make_updater(plot_names=ToyTB.PLOT_NAMES, template=TEMPLATE, **opts) -> PlotUpdaterMPL:
    _, axs = plt.subplots(1, len(plot_names), squeeze=False)
    return PlotUpdaterMPL(ToyTB, dict(zip(plot_names, axs[0])), template, **opts)

def ydata(upd: PlotUpdaterMPL, plot: str, key: str, role: int) -> np.ndarray:
    return np.asarray(upd.lines[(plot, key)][role].get_ydata(), dtype=float)


def test_redraw_makes_a_line_pair_per_template_curve():
    upd = make_updater()
    assert set(upd.lines) == {(p, k) for p in ToyTB.PLOT_NAMES for k in ('k1', 'k2')}
    for ref, main in upd.lines.values():
        assert np.size(ref.get_xdata()) == np.size(main.get_xdata()) == 0
        np.testing.assert_array_equal(ref.get_color(), main.get_color())
    assert not np.array_equal(upd.lines[('free', 'k1')][MAIN].get_color(),
                              upd.lines[('free', 'k2')][MAIN].get_color())
    legend = upd.axes['free'].get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ['free k1', 'free k2']


def test_axes_subset_and_unknown_plot_names():
    upd = make_updater(plot_names=('free',))
    assert {p for p, _ in upd.lines} == {'free'}
    with pytest.raises(ValueError):
        make_updater(plot_names=('free', 'nonesuch'))


def test_update_sets_given_results_and_keeps_others():
    upd = make_updater()
    upd.update(result_ref=toy({'k1': [1, 2, 3], 'k2': [4, 5, 6]}))
    upd.update(result_main=toy({'k1': [7, 8, 9], 'k2': [1, 1, 1]}))
    np.testing.assert_array_equal(ydata(upd, 'free', 'k1', REF), [1, 2, 3])
    np.testing.assert_array_equal(ydata(upd, 'free', 'k1', MAIN), [7, 8, 9])

    upd.update(result_ref=None)
    assert len(ydata(upd, 'free', 'k1', REF)) == 0
    np.testing.assert_array_equal(ydata(upd, 'free', 'k1', MAIN), [7, 8, 9])


def test_update_blanks_missing_curves_and_ignores_extra_ones():
    upd = make_updater()
    upd.update(result_main=toy({'k1': [1, 2, 3], 'k2': [4, 5, 6]}))
    upd.update(result_main=toy({'k1': [3, 2, 1], 'k3': [0, 0, 0]}))
    np.testing.assert_array_equal(ydata(upd, 'free', 'k1', MAIN), [3, 2, 1])
    assert len(ydata(upd, 'free', 'k2', MAIN)) == 0
    assert ('free', 'k3') not in upd.lines


def test_redraw_merges_options_and_reapplies_results():
    upd = make_updater(scale=1.0)
    upd.update(result_main=toy({'k1': [1, 2, 3]}), result_ref=toy({'k2': [4, 5, 6]}))
    upd.redraw(scale=2.0)
    assert upd.opts['scale'] == 2.0
    np.testing.assert_array_equal(ydata(upd, 'free', 'k1', MAIN), [2, 4, 6])
    np.testing.assert_array_equal(ydata(upd, 'free', 'k2', REF), [8, 10, 12])

    upd.redraw(template=toy({'k3': [np.nan]}))
    assert {k for _, k in upd.lines} == {'k3'}
    assert upd.opts['scale'] == 2.0


def test_autoscale_and_hold_scales():
    upd = make_updater()
    ax = upd.axes['free']
    upd.update(result_main=toy({'k1': [0, 5, 10]}))
    lo, hi = ax.get_ylim()
    assert lo <= 0 and 10 <= hi < 100

    upd.hold_scales()
    upd.update(result_main=toy({'k1': [100, 150, 200]}))
    assert ax.get_ylim() == (lo, hi)
    upd.redraw()
    assert ax.get_ylim() == (lo, hi)

    upd.autoscale_scales()
    assert ax.get_ylim()[1] >= 200


def test_axes_with_autoscale_off_are_never_rescaled():
    upd = make_updater()
    upd.update(result_main=toy({'k1': [100, 150, 200]}))
    assert upd.axes['fixed'].get_ylim() == (0, 1)
    upd.redraw()
    upd.autoscale_scales()
    assert upd.axes['fixed'].get_ylim() == (0, 1)


# --- Real testbenches, against the analytical trivial_xtor ---

needs_model = pytest.mark.skipif('COMPYCT_OPENVAF_CMD' not in os.environ,
                                 reason="COMPYCT_OPENVAF_CMD not set; cannot compile trivial_xtor")

@pytest.fixture(scope="module")
def analytic():
    from compyct.examples.trivial_xtor_defs import TrivialXtor, get_trivial_xtor_model
    txmod = get_trivial_xtor_model()
    dut = XtorDUT({'l': 2e-6}, ref=txmod)
    return TrivialXtor(txmod.param_schema.mpp_(**dict(dut.iparams)).filled())


def make_tb(name: str) -> BaseTestBench:
    from compyct.testbenches.dc_iv import DCIdVd, DCIdVg
    from compyct.testbenches.noise import XtorIDriveNoiseFigureTB, XtorVDriveNoiseFigureTB
    nf_freqs = [1e6, 1e8, 1e9, 1e10]
    match name:
        case 'IdVg': return DCIdVg('IdVg', RectangularSweepPlan(slice(0, 1, .1), [.05, 1]))
        case 'IdVd': return DCIdVd('IdVd', RectangularSweepPlan(slice(0, 1, .1), [0, .5, 1]))
        case 'NF': return XtorVDriveNoiseFigureTB(
            'NF', freq_sweep=nf_freqs,
            sweep_plan=RectangularSweepPlan(slice(.5, 1, .5), [.5, 1], names=('gate', 'drain')))
        case 'NFI': return XtorIDriveNoiseFigureTB(
            'NFI', freq_sweep=nf_freqs, vg_bounds=(-.5, 1.5),
            sweep_plan=RectangularSweepPlan({'start': 1e-6, 'stop': 1e-4, 'nump': 3}, [.5, 1],
                                            names=('drain_current', 'drain')))
    raise KeyError(name)

TB_NAMES = ['IdVg', 'IdVd', 'NF', 'NFI']
NF_PATCH = {'rg': 1e4, 'fnscale': 1e-16}
"""Keeps the noise parameters non-degenerate, as in test_testbenches."""

def eval_analytic(analytic, tb: BaseTestBench) -> Result:
    from compyct.examples.trivial_xtor_defs import TrivialXtor
    return TrivialXtor(analytic.patch | NF_PATCH).eval_testbench(tb)


@needs_model
@pytest.mark.parametrize('name', TB_NAMES)
def test_empty_result_has_the_structure_of_a_real_one(analytic, name):
    """Same keys, array shapes and metadata as a result, and all-NaN.  Each key's fields are a
    superset of the result's: a DC result has the width-normalized currents only if the DUT
    has a width, which empty_result() can't know, so it always has them."""
    tb = make_tb(name)
    real, empty = eval_analytic(analytic, tb), tb.empty_result()
    assert type(empty) is type(real)
    real_meta, empty_meta = msgspec.structs.asdict(real), msgspec.structs.asdict(empty)
    for field in real_meta:
        if field == 'data': continue
        if isinstance(real_meta[field], np.ndarray):
            np.testing.assert_array_equal(empty_meta[field], real_meta[field], err_msg=field)
        else:
            assert empty_meta[field] == real_meta[field], field

    assert empty.data.keys() == real.data.keys()
    for key, fields in real.data.items():
        assert set(fields) <= set(empty.data[key]), key
        if name.startswith('NF'):
            assert set(fields) == set(empty.data[key]), key
        for f, arr in fields.items():
            assert empty.data[key][f].shape == np.shape(arr), (key, f)
        assert all(np.isnan(a).all() for a in empty.data[key].values()), key


@needs_model
@pytest.mark.parametrize('name', TB_NAMES)
def test_quickplot_draws(analytic, name):
    tb = make_tb(name)
    real = eval_analytic(analytic, tb)
    opts: dict[str, Any] = {'normalize_y': True} if name.startswith('Id') else {}
    upd = real.quickplot_mpl(ref=eval_analytic(analytic, tb), **opts)
    assert isinstance(upd, PlotUpdaterMPL)
    assert tuple(upd.axes) == type(tb).PLOT_NAMES
    next(iter(upd.axes.values())).figure.canvas.draw()


@needs_model
@pytest.mark.parametrize('name', TB_NAMES)
def test_plot_from_empty_template_draws_then_updates(analytic, name):
    tb = make_tb(name)
    tbclass = type(tb)
    opts: dict[str, Any] = {'normalize_y': True} if name.startswith('Id') else {}
    plot_names = tbclass.PLOT_NAMES[-1:]
    _, ax = plt.subplots()
    upd = PlotUpdaterMPL(tbclass, {plot_names[0]: ax}, tb.empty_result(), **opts)
    ax.figure.canvas.draw()
    upd.update(result_main=eval_analytic(analytic, tb))
    ax.figure.canvas.draw()
    assert all(np.isfinite(np.asarray(main.get_ydata(), dtype=float)).any()
               for _, main in upd.lines.values())


@needs_model
def test_quickplot_plot_names_subset(analytic):
    tb = make_tb('NF')
    upd = type(tb).quickplot_mpl(eval_analytic(analytic, tb), plot_names=['GammaOpt', 'NFmin'])
    assert list(upd.axes) == ['GammaOpt', 'NFmin']
