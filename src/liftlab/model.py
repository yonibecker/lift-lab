"""Hierarchical Bayesian model of incremental revenue per shopper.

Flows share information: a flow with little data is pulled toward what flows in this store usually
do, and a flow with plenty of data mostly speaks for itself. Priors are centered on "no effect".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

ARMS = ("control", "treatment")


@dataclass(frozen=True)
class Posterior:
    flows: list[str]
    draws: np.ndarray  # (n_draws, n_flows): incremental $ per eligible shopper
    divergences: int
    max_rhat: float

    def table(self) -> pd.DataFrame:
        low, high = np.quantile(self.draws, [0.05, 0.95], axis=0)
        return pd.DataFrame(
            {
                "estimate": self.draws.mean(axis=0),
                "low": low,
                "high": high,
                "sd": self.draws.std(axis=0),
                "p_positive": (self.draws > 0).mean(axis=0),
            },
            index=pd.Index(self.flows, name="flow"),
        )


class LiftModel:
    """Compiles once for a given number of flows, then fits any number of stores quickly."""

    def __init__(self, n_flows: int):
        import nutpie

        self.n_flows = n_flows
        self._compiled = nutpie.compile_pymc_model(_build(n_flows))

    def fit(
        self, summary: pd.DataFrame, *, draws: int = 1000, chains: int = 4, cores: int = 4,
        seed: int = 0,
    ) -> Posterior:
        import arviz as az
        import nutpie

        flows, data = _arrays(summary)
        if len(flows) != self.n_flows:
            raise ValueError(f"model built for {self.n_flows} flows, got {len(flows)}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = nutpie.sample(
                self._compiled.with_data(**data), draws=draws, tune=1000, chains=chains,
                cores=cores, seed=seed, target_accept=0.95, progress_bar=False,
            )
            rhat = az.rhat(trace, var_names=["incremental"])["incremental"]
        values = trace.posterior["incremental"].to_numpy().reshape(-1, self.n_flows)
        return Posterior(
            flows=flows,
            draws=values,
            divergences=int(trace.sample_stats["diverging"].sum()),
            max_rhat=float(np.max(np.asarray(rhat))),
        )


def _arrays(summary: pd.DataFrame) -> tuple[list[str], dict[str, np.ndarray]]:
    flows = list(dict.fromkeys(summary["flow"]))
    wide = summary.set_index(["flow", "arm"])

    def grid(column: str, dtype: str) -> np.ndarray:
        return np.array([[wide.loc[(f, a), column] for a in ARMS] for f in flows], dtype=dtype)

    buyers, log_mean = grid("buyers", "int64"), grid("log_mean", "float64")
    total = buyers.sum()
    typical = float((buyers * log_mean).sum() / total) if total else 4.0
    return flows, {
        "shoppers": grid("shoppers", "int64"),
        "buyers": buyers,
        "log_mean": log_mean,
        "log_sse": grid("log_sse", "float64"),
        "typical_log_value": np.float64(typical),
    }


def _build(n_flows: int):
    import pymc as pm

    zeros = np.zeros((n_flows, 2))
    with pm.Model() as model:
        shoppers = pm.Data("shoppers", zeros.astype("int64") + 100)
        buyers = pm.Data("buyers", zeros.astype("int64") + 5)
        log_mean = pm.Data("log_mean", zeros + 4.0)
        log_sse = pm.Data("log_sse", zeros + 1.0)
        typical = pm.Data("typical_log_value", np.float64(4.0))
        treated = np.array([0.0, 1.0])

        # Who buys. Each flow has its own baseline; effects are partially pooled.
        base = pm.Normal("base", -3.0, 1.0, shape=n_flows)
        lift_mean = pm.Normal("lift_mean", 0.0, 0.2)
        lift_sd = pm.HalfNormal("lift_sd", 0.3)
        lift_z = pm.Normal("lift_z", 0.0, 1.0, shape=n_flows)
        lift = pm.Deterministic("lift", lift_mean + lift_sd * lift_z)
        logit_p = base[:, None] + lift[:, None] * treated
        pm.Binomial("purchases", n=shoppers, logit_p=logit_p, observed=buyers)

        # How much they spend. Discounts can make this effect negative.
        value = pm.Normal("value", typical, 1.0, shape=n_flows)
        value_sd = pm.HalfNormal("value_sd", 0.15)
        value_z = pm.Normal("value_z", 0.0, 1.0, shape=n_flows)
        spread = pm.HalfNormal("spread", 1.0)
        mu = value[:, None] + (value_sd * value_z)[:, None] * treated
        # Normal likelihood of log order values, written with sufficient statistics.
        pm.Potential(
            "order_values",
            (
                -buyers * pm.math.log(spread)
                - (log_sse + buyers * (log_mean - mu) ** 2) / (2 * spread**2)
            ).sum(),
        )

        per_shopper = pm.math.sigmoid(logit_p) * pm.math.exp(mu + spread**2 / 2)
        pm.Deterministic("incremental", per_shopper[:, 1] - per_shopper[:, 0])
    return model
