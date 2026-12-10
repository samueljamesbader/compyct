"""Check embeddings of lumped networks against their analytical S-parameters."""
from typing import TYPE_CHECKING, Callable, Literal

import pytest

if TYPE_CHECKING:
    import numpy as np
    from skrf import Network

type CompType = Literal['resistor', 'capacitor', 'inductor']
"""Kind of lumped element; also the name of its series element in an skrf Media."""


def _series_and_shunt(freq: np.ndarray, comp_type: CompType, z0: float)\
        -> tuple[Callable[[float], Network], Callable[[float], Network]]:
    """Constructors ``(series, shunt)`` of 2-port comp_type elements over ``freq``, referenced to z0."""
    from skrf import Frequency
    from skrf.media import DefinedGammaZ0
    if comp_type not in ('resistor', 'capacitor', 'inductor'):
        raise ValueError(f"Unrecognized comp_type {comp_type!r}")
    # type-ignore: skrf's NumberLike is built on numbers.Number, which pyright doesn't match to float
    med = DefinedGammaZ0(frequency=Frequency.from_f(freq, unit='Hz'), z0=z0) # type: ignore[arg-type]
    return getattr(med, comp_type), getattr(med, 'shunt_'+comp_type)


def tnet_spars(freq: np.ndarray, t1: float, t2: float, tb: float,
               comp_type: CompType, z0: float = 50.0) -> Network:
    """S-parameters of a T-network of like components.

        port1 --[t1]--+--[t2]-- port2
                      |
                     [tb]
                      |
                     gnd

    Args:
        freq: Frequencies [Hz].
        t1, t2, tb: Left-arm, right-arm and leg values (in ohms, farads or henries, depending on comp_type).
        comp_type: Kind of element making up all three branches.
        z0: Reference impedance [ohm].
    """
    series, shunt = _series_and_shunt(freq, comp_type, z0)
    return series(t1) ** shunt(tb) ** series(t2)


def pinet_spars(freq: np.ndarray, p1: float, p2: float, pb: float,
                comp_type: CompType, z0: float = 50.0) -> Network:
    """S-parameters of a pi-network of like components.

        port1 --+--[pb]--+-- port2
                |        |
               [p1]     [p2]
                |        |
               gnd      gnd

    Args:
        freq: Frequencies [Hz].
        p1, p2, pb: Left-leg, right-leg and bridge values (in ohms, farads or henries, depending on comp_type).
        comp_type: Kind of element making up all three branches.
        z0: Reference impedance [ohm].
    """
    series, shunt = _series_and_shunt(freq, comp_type, z0)
    return shunt(p1) ** series(pb) ** shunt(p2)


def embed_network_in_pi(inner: Network, pi: Network) -> Network:
    """``inner`` with the 2-port ``pi`` connected in parallel with it (port-to-port, common ground).

    Parallel-connected 2-ports add their Y-parameters.  Both must share frequencies and z0.
    """
    import numpy as np
    if inner.frequency != pi.frequency: raise ValueError("Networks must share frequencies")
    if not np.allclose(inner.z0, pi.z0): raise ValueError("Networks must share z0")
    out = inner.copy()
    out.y = inner.y + pi.y
    return out


def embed_network_in_t(inner: Network, t: Network) -> Network:
    """``inner`` with the 2-port ``t`` connected in series with it (series-series connection).

    For a T-network, this puts its arms in series with the ports and its leg in series with the
    ground return.  Series-connected 2-ports add their Z-parameters.  Both must share frequencies and z0.
    """
    import numpy as np
    if inner.frequency != t.frequency:
        raise ValueError("Networks must share frequencies")
    if not np.allclose(inner.z0, t.z0):
        raise ValueError("Networks must share z0")
    out = inner.copy()
    out.z = inner.z + t.z
    return out


########################################################################################################
# Tests

FREQ = [1e8, 1e9, 1e10]
CORE = {'t1': 10., 't2': 20., 'tb': 30.}
"""tpad_res_network values: a resistive T."""
SERIES = {'t1': ('R1', 5.), 't2': ('R2', 7.), 'tb': ('R3', 3.)}
"""Series embedding elements: a resistive T (arms on t1, t2; leg in the tb return)."""
SHUNT = {('t1', 'tb'): ('Cp1', 1e-12), ('t2', 'tb'): ('Cp2', 2e-12), ('t1', 't2'): ('Cpb', .5e-12)}
"""Shunt embedding elements: a capacitive pi."""

def _expected(order: str, core: dict[str, float] = CORE, cpb: float = SHUNT[('t1', 't2')][1]) -> Network:
    """Analytical S-parameters, optionally with altered core values or bridge capacitance."""
    import numpy as np
    f = np.asarray(FREQ)
    core_net = tnet_spars(f, core['t1'], core['t2'], core['tb'], 'resistor')
    t = tnet_spars(f, SERIES['t1'][1], SERIES['t2'][1], SERIES['tb'][1], 'resistor')
    pi = pinet_spars(f, SHUNT[('t1', 'tb')][1], SHUNT[('t2', 'tb')][1], cpb, 'capacitor')
    match order:
        case 'series_in_shunt': return embed_network_in_pi(embed_network_in_t(core_net, t), pi)
        case 'shunt_in_series': return embed_network_in_t(embed_network_in_pi(core_net, pi), t)
        case _: raise ValueError(order)

def _setup(order: str, where: str):
    """SParTB, DUT and model for tpad_res_network, with the embedding given to the testbench,
    or to a SimplifierSubCircuitModel wrapping it.

    In the latter case, the bridge capacitance is the wrapper's (alterable) parameter ``cpb``.
    """
    from compyct.definitions.param_schema import ParamDef, ParamPlace
    from compyct.definitions.testbench import NilEmbedding
    from compyct.examples.lumped_examples import tpad_res_network
    from compyct.model.embeddings import SeriesInShuntEmbedding, ShuntInSeriesEmbedding
    from compyct.model.subcircuit_model import SimplifierSubCircuitModel
    from compyct.testbenches.spar import SParTB
    emb_cls = {'series_in_shunt': SeriesInShuntEmbedding, 'shunt_in_series': ShuntInSeriesEmbedding}[order]
    match where:
        case 'testbench':
            model, tb_embedding = tpad_res_network, emb_cls(series=SERIES, shunt=SHUNT)
        case 'model':
            elt, cpb = SHUNT[('t1', 't2')]
            shunt = SHUNT | {('t1', 't2'): (elt, 'cpb')}
            model = SimplifierSubCircuitModel(core_model=tpad_res_network,
                new_params={'cpb': ParamDef(default=cpb, place=ParamPlace.MODEL, dtype=float,
                                            units='F', description="Bridge capacitance")},
                transformations={}, embedding=emb_cls(series=SERIES, shunt=shunt))
            tb_embedding = NilEmbedding()
        case _: raise ValueError(where)
    tb = SParTB("embed", freq_sweep=FREQ, ports=(('t1', 'tb'), ('t2', 'tb')), biases={},
                gnd_at='tb', embedding=tb_embedding)
    return tb, model.get_dut(CORE), model

def _assert_matches(result, expected: Network):
    import numpy as np
    np.testing.assert_allclose(result.to_networks()[(0.0, 0.0)].s, expected.s, atol=1e-9)


WHERE = pytest.mark.parametrize("where", ['testbench', 'model'])
ORDER = pytest.mark.parametrize("order", ['series_in_shunt', 'shunt_in_series'])

@WHERE
@ORDER
def test_lumped_embedding(order, where):
    """A T-pad embedded in a series T and a shunt pi matches the analytical cascade, in either order,
    whether the embedding is applied by the testbench or by a SimplifierSubCircuitModel."""
    tb, dut, model = _setup(order, where)
    _assert_matches(tb.run_isolated_sim(dut, model), _expected(order))


@WHERE
@ORDER
def test_lumped_embedding_repeater_alter(order, where):
    """Altering the embedded DUT's parameter -- and, when the embedding is in the model, an
    embedding parameter -- through the repeater matches the analytical cascade."""
    tb, dut, model = _setup(order, where)
    repeater = tb.get_repeater(dut, model)
    _assert_matches(repeater.run_analyses(), _expected(order))

    repeater.alter_addressed(t1=15.)
    _assert_matches(repeater.run_analyses(), _expected(order, core=CORE | {'t1': 15.}))

    if where == 'model':
        repeater.alter_addressed(cpb=1e-12)
        _assert_matches(repeater.run_analyses(), _expected(order, core=CORE | {'t1': 15.}, cpb=1e-12))

    # And back again
    repeater.alter_addressed(t1=CORE['t1'], **({'cpb': SHUNT[('t1', 't2')][1]} if where == 'model' else {}))
    _assert_matches(repeater.run_analyses(), _expected(order))


def test_lumped_embedding_order_matters():
    """Sanity check on the above: the two nestings are distinguishable at these values."""
    import numpy as np
    assert np.max(np.abs(_expected('series_in_shunt').s - _expected('shunt_in_series').s)) > 1e-2
