import numpy as np
import pytest

from liftlab.benchmark import analyze, experiments_for
from liftlab.decide import Verdict, _verdict
from liftlab.measure import summarize
from liftlab.model import LiftModel
from liftlab.simulate import FlowSpec, simulate_store


@pytest.fixture(scope="module")
def model():
    return LiftModel(3)


def test_recovers_large_known_effects(model):
    flows = (
        FlowSpec("Good", 1500, 0.08, 0.6),
        FlowSpec("Nothing", 1500, 0.08, 0.0),
        FlowSpec("Harmful", 1500, 0.15, 0.0, aov_multiplier=0.6),
    )
    store = simulate_store(flows, weeks=12, holdout=0.5, seed=3)
    result = analyze(store, flows, model, weeks=12, holdout=0.5)
    assert result.loc["Good", "verdict"] == Verdict.KEEP
    assert result.loc["Harmful", "verdict"] == Verdict.STOP
    assert (np.abs(result["estimate"] - result["true_per_shopper"]) < 3 * result["sd"]).all()
    # The headline claim: attribution credits a flow that does nothing.
    assert result.loc["Nothing", "true_per_shopper"] == 0
    assert result.loc["Nothing", "attributed_per_shopper"] > 0.5


def test_works_when_nobody_bought(model):
    flows = tuple(FlowSpec(f"F{i}", 5, 1e-9, 0.0) for i in range(3))
    store = simulate_store(flows, weeks=4, holdout=0.5, seed=0)
    summary = summarize(store.events, store.assignments, experiments_for(flows, 0.5), store.as_of)
    assert summary["buyers"].sum() == 0
    assert np.isfinite(model.fit(summary, draws=200).draws).all()


def test_verdict_rules():
    assert _verdict(0.95, 0, 0.5) == Verdict.KEEP
    assert _verdict(0.05, 0, 0.5) == Verdict.STOP
    assert _verdict(0.80, 6, 0.5) == Verdict.KEEP_TESTING
    assert _verdict(0.55, 400, 0.5) == Verdict.NO_CLEAR_EFFECT
    assert _verdict(0.99, 0, 1e-6) == Verdict.BROKEN_SPLIT
    assert _verdict(0.99, 0, float("nan")) == Verdict.BROKEN_SPLIT
