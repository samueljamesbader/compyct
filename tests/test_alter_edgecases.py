"""Edge cases of altering parameters through a Repeater: $param_given, and defaults that
depend on other parameters.

The DUT is alter_edgecases.va: each parameter X drives the current of terminal X_val to its
value, and the current of X_pg to $param_given(X).  So one operating point reads back every
parameter's value, and whether the model counts it as given.
"""
import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from compyct.definitions.testbench import Result, TestBench as _TestBench  # alias: keep pytest from collecting it

if TYPE_CHECKING:
    from compyct.definitions.param_schema import ParamPatchLike
    from compyct.definitions.testbench import DUT, Model, AlterableStructure, RawResult
    from compyct.util.inspice_util import Simulation

# Environment (incl. .env) is loaded by the repo-root conftest.py
if 'COMPYCT_OPENVAF_CMD' not in os.environ:
    pytest.skip("COMPYCT_OPENVAF_CMD not set; cannot compile alter_edgecases", allow_module_level=True)

VAFILE = Path(__file__).parent / "alter_edgecases.va"
PARAMS = ('a', 'b', 'c', 'd', 'e', 'f')
LO = 'lo'


class TerminalCurrentsResult(Result, kw_only=True):
    data: dict[str, float]
    """Current [A] into each terminal of the DUT (except lo), keyed by terminal name."""

class TerminalCurrentsTB(_TestBench[TerminalCurrentsResult]):
    """Holds every DUT terminal at 1 V, except lo at ground, and reads the operating-point currents."""
    resultant: ClassVar[type[TerminalCurrentsResult]] = TerminalCurrentsResult

    def __init__(self, name: str = "TermCurrents"):
        super().__init__(name)

    def get_simulation(self, dut: DUT, model: Model,
                       override_mparams: ParamPatchLike = {}) -> tuple[Simulation, AlterableStructure]:
        from compyct.util.inspice_util import new_circuit, simulation_from_circuit
        circuit = new_circuit(self.name)
        netmap = {}
        for term in model.term_order:
            if term == LO:
                netmap[term] = circuit.gnd
            else:
                circuit.V(term, f'n_{term}', circuit.gnd, 1.0)
                netmap[term] = f'n_{term}'
        self._terms = [t for t in model.term_order if t != LO]
        alts = self.embedding.add_to_circuit(circuit, netmap, dut, model, override_mparams=override_mparams)
        simulation = simulation_from_circuit(circuit)
        simulation.operating_point(run=False, analysis_name='op')
        return simulation, alts

    def process_raw_simulation_result(self, raw_result: RawResult, dut: DUT) -> TerminalCurrentsResult:
        # The source current flows into its + terminal, i.e. out of the DUT terminal
        op = raw_result['op']
        data = {t: -float(op.branches[f'V{t}'][0]) for t in self._terms}
        return self.resultant(data=data, testbench=self.registry_key())


def expected(given: dict[str, float|int|str]) -> dict[str, float]:
    """The terminal currents alter_edgecases.va should give, if exactly the parameters in
    `given` are given (with those values), and the rest take their defaults."""
    a = given.get('a', 1.0)
    vals = {'a': a, 'b': given.get('b', 2*a), 'c': given.get('c', 3.0),
            'd': given.get('d', 10*a), 'e': given.get('e', 5),
            'f': 1.0 if given.get('f', "x") == "y" else 0.0}
    return {f'{p}_val': float(vals[p]) for p in PARAMS} | {f'{p}_pg': float(p in given) for p in PARAMS}

def assert_state(repeater, given: dict[str, float|int|str]):
    """Run the repeater and check every parameter's value and given-ness."""
    got = repeater.run_analyses().data
    exp = expected(given)
    assert got.keys() == exp.keys()
    mismatches = {k: (got[k], exp[k]) for k in exp if got[k] != pytest.approx(exp[k])}
    assert not mismatches, f"(got, expected) for given={given}: {mismatches}"


@pytest.fixture(scope="module")
def model():
    from compyct.model.vamodel import VaModel
    return VaModel.from_va_file(VAFILE, safe_only=False)

def make_repeater(model, override_mparams: ParamPatchLike = {}):
    return TerminalCurrentsTB().get_repeater(model.get_dut(), model, override_mparams=override_mparams)

@pytest.fixture
def repeater(model):
    return make_repeater(model)


# ---- Baseline and simple not-given -> given alterations -------------------------------------

def test_initial_defaults(repeater):
    """Nothing given: all defaults, including those that depend on other defaults."""
    assert_state(repeater, {})

@pytest.mark.parametrize("param, value", [
    ('a', 4.0),   # model real, static default
    ('b', 2.5),   # model real, default depends on a
    ('c', 7.0),   # instance real, static default
    ('d', 1.5),   # instance real, default depends on a model param
    ('e', 6),     # model integer
    ('f', "y"),   # model string
])
def test_alter_to_non_default(repeater, param, value):
    assert_state(repeater, {})
    repeater.alter_addressed(**{param: value})
    assert_state(repeater, {param: value})

def test_alter_repeatedly(repeater):
    """Altering an already-given parameter again."""
    repeater.alter_addressed(a=4.0, c=7.0)
    assert_state(repeater, {'a': 4.0, 'c': 7.0})
    repeater.alter_addressed(a=0.5, c=8.0)
    assert_state(repeater, {'a': 0.5, 'c': 8.0})


# ---- Dependent defaults ---------------------------------------------------------------------

def test_dependent_defaults_follow(repeater):
    """b and d are not given, so they follow a (model -> model, and model -> instance)."""
    repeater.alter_addressed(a=4.0)
    assert_state(repeater, {'a': 4.0})
    repeater.alter_addressed(a=0.5)
    assert_state(repeater, {'a': 0.5})

def test_given_dependents_do_not_follow(repeater):
    """Once b and d are given, altering a no longer changes them."""
    repeater.alter_addressed(b=2.5, d=1.5)
    assert_state(repeater, {'b': 2.5, 'd': 1.5})
    repeater.alter_addressed(a=4.0)
    assert_state(repeater, {'a': 4.0, 'b': 2.5, 'd': 1.5})


# ---- Model card -----------------------------------------------------------------------------

def test_model_card_params(model):
    """Parameters given on the model card, including the instance parameter c, count as given."""
    rep = make_repeater(model, override_mparams={'a': 2.0, 'c': 5.0})
    assert_state(rep, {'a': 2.0, 'c': 5.0})

def test_model_card_instance_param_overridden(model):
    """An instance alteration overrides an instance parameter given on the model card."""
    rep = make_repeater(model, override_mparams={'c': 5.0})
    rep.alter_addressed(c=6.0)
    assert_state(rep, {'c': 6.0})


# ---- Altering a not-given parameter to the value it already has ----------------------------
# VACASK's writeParameter only flags the model/instance for setup if the value changes; for
# Int and Real it doesn't count "was not given" as a change (String does).  So the parameter
# becomes given, but setup doesn't rerun, and $param_given stays stale until something else
# triggers it.

KNOWN_STALE_GIVEN = pytest.mark.xfail(strict=True, reason=(
    "VACASK doesn't re-run setup when a not-given Int/Real parameter is set to its current value"))

@pytest.mark.parametrize("param, value", [
    pytest.param('a', 1.0, marks=KNOWN_STALE_GIVEN),   # model real
    pytest.param('b', 2.0, marks=KNOWN_STALE_GIVEN),   # model real, dependent default
    pytest.param('c', 3.0, marks=KNOWN_STALE_GIVEN),   # instance real
    pytest.param('d', 10.0, marks=KNOWN_STALE_GIVEN),  # instance real, dependent default
    pytest.param('e', 5, marks=KNOWN_STALE_GIVEN),     # model integer
    ('f', "x"),                                        # model string: handled
])
def test_alter_to_current_value(repeater, param, value):
    assert_state(repeater, {})
    repeater.alter_addressed(**{param: value})
    assert_state(repeater, {param: value})

def test_alter_to_current_value_then_other_param(repeater):
    """The stale given-flag above gets picked up once an unrelated alteration triggers setup.

    Documents the current history-dependent behavior: if the above is fixed, the first check
    here fails and this test should be folded into test_alter_to_current_value."""
    repeater.alter_addressed(a=1.0)
    assert_state(repeater, {})  # Wrong: a should count as given
    repeater.alter_addressed(e=6)
    assert_state(repeater, {'a': 1.0, 'e': 6})


# ---- given -> not-given ---------------------------------------------------------------------
# Not supported yet: the Repeater raises NotImplementedError.

@pytest.mark.parametrize("param", PARAMS)
def test_unset_never_given(repeater, param):
    with pytest.raises(NotImplementedError):
        repeater.alter_addressed(**{param: None})

@pytest.mark.parametrize("param, value", [('a', 4.0), ('c', 7.0), ('e', 6), ('f', "y")])
def test_unset_after_alter(repeater, param, value):
    repeater.alter_addressed(**{param: value})
    with pytest.raises(NotImplementedError):
        repeater.alter_addressed(**{param: None})

def test_unset_model_card_param(model):
    rep = make_repeater(model, override_mparams={'a': 2.0, 'c': 5.0})
    for param in ('a', 'c'):
        with pytest.raises(NotImplementedError):
            rep.alter_addressed(**{param: None})
