"""Check the model against many random stores whose true effects are known."""

from __future__ import annotations

import numpy as np
import pandas as pd

from liftlab.decide import Verdict, decide
from liftlab.measure import Experiment, simple_difference, summarize
from liftlab.model import LiftModel
from liftlab.simulate import START, FlowSpec, Store, random_flows, simulate_store


def experiments_for(flows: tuple[FlowSpec, ...], holdout: float) -> list[Experiment]:
    return [Experiment(f.name, f.trigger, START, holdout) for f in flows]


def analyze(
    store: Store, flows: tuple[FlowSpec, ...], model: LiftModel, *, weeks: int, holdout: float,
    **fit_options,
) -> pd.DataFrame:
    """Full pipeline for one simulated store, with truth and rival estimates alongside."""
    summary = summarize(
        store.events, store.assignments, experiments_for(flows, holdout), store.as_of
    )
    posterior = model.fit(summary, **fit_options)
    result = decide(posterior, summary, weeks)
    result = result.join(simple_difference(summary).add_prefix("simple_"))
    result = result.join(store.truth.set_index("flow"))
    return result.assign(divergences=posterior.divergences, max_rhat=posterior.max_rhat)


def run_benchmark(
    stores: int = 40, *, weeks: int = 12, holdout: float = 0.3, n_flows: int = 6, seed: int = 1
) -> pd.DataFrame:
    model = LiftModel(n_flows)
    results = []
    for i in range(stores):
        rng = np.random.default_rng([seed, i])
        flows = random_flows(rng, n_flows)
        store = simulate_store(
            flows, weeks=weeks, holdout=holdout, seed=int(rng.integers(2**32))
        )
        result = analyze(store, flows, model, weeks=weeks, holdout=holdout, draws=500, seed=i)
        results.append(result.assign(store=i))
    return pd.concat(results).reset_index()


def score(results: pd.DataFrame) -> dict[str, float]:
    truth = results["true_per_shopper"]

    def rmse(column: str) -> float:
        return float(np.sqrt(np.mean((results[column] - truth) ** 2)))

    def coverage(low: str, high: str) -> float:
        return float(((results[low] <= truth) & (truth <= results[high])).mean())

    keep, stop = results["verdict"] == Verdict.KEEP, results["verdict"] == Verdict.STOP
    wrong = (keep & (truth <= 0)) | (stop & (truth >= 0))
    decided = keep | stop
    return {
        "flows": len(results),
        "rmse_attribution": rmse("attributed_per_shopper"),
        "rmse_simple_ab": rmse("simple_estimate"),
        "rmse_liftlab": rmse("estimate"),
        "coverage90_simple_ab": coverage("simple_low", "simple_high"),
        "coverage90_liftlab": coverage("low", "high"),
        "width90_simple_ab": float((results["simple_high"] - results["simple_low"]).mean()),
        "width90_liftlab": float((results["high"] - results["low"]).mean()),
        "share_decided": float(decided.mean()),
        "wrong_among_decided": float(wrong.sum() / decided.sum()) if decided.any() else np.nan,
        "stores_with_divergences": int(results.groupby("store")["divergences"].first().gt(0).sum()),
        "worst_rhat": float(results["max_rhat"].max()),
    }
