"""A synthetic store in which the true effect of every flow is known.

Output has the same shape as data pulled from Klaviyo (an event log plus a group stamped on each
profile), so the measurement code cannot tell the difference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ORDER = "Placed Order"
START = pd.Timestamp("2026-09-01", tz="UTC")


@dataclass(frozen=True)
class FlowSpec:
    name: str
    weekly_entrants: int
    base_rate: float  # typical purchase rate without the flow
    lift: float  # true effect on purchase, in log-odds
    aov: float = 70.0  # mean order value without the flow
    aov_multiplier: float = 1.0  # below 1 when the flow gives a discount

    @property
    def trigger(self) -> str:
        return f"Entered {self.name}"


@dataclass(frozen=True)
class Store:
    events: pd.DataFrame  # profile_id, metric, time, value
    assignments: pd.DataFrame  # profile_id, flow, arm
    truth: pd.DataFrame  # per flow: true and attributed $ per entrant / treated shopper
    as_of: pd.Timestamp


DEMO_FLOWS = (
    FlowSpec("Abandoned Cart", 450, 0.060, 0.40),
    FlowSpec("Browse Abandonment", 700, 0.025, 0.20),
    FlowSpec("Welcome Series", 300, 0.050, 0.35),
    FlowSpec("Win-back", 250, 0.020, 0.00),
    FlowSpec("Post-purchase", 350, 0.040, 0.05),
    FlowSpec("VIP Coupon", 150, 0.180, 0.05, aov=90.0, aov_multiplier=0.75),
)


def simulate_store(
    flows: tuple[FlowSpec, ...] = DEMO_FLOWS,
    *,
    weeks: int = 12,
    holdout: float = 0.3,
    window_days: int = 14,
    attribution_days: float = 5.0,
    n_profiles: int = 20_000,
    seed: int = 0,
) -> Store:
    """Simulate `weeks` of entries, plus enough time for every outcome window to finish."""
    rng = np.random.default_rng(seed)
    # Shoppers who are keener buy more *and* open more email. This is what fools attribution.
    intent = rng.normal(size=n_profiles)
    log_sd = 0.6
    events, assignments, truth = [], [], []

    for flow in flows:
        n = flow.weekly_entrants * weeks
        if n > n_profiles:
            raise ValueError(f"{flow.name} needs {n} profiles but the store has {n_profiles}")
        ids = rng.choice(n_profiles, size=n, replace=False)
        treated = rng.random(n) >= holdout
        entered = rng.uniform(0, weeks * 7, size=n)

        base = logit(flow.base_rate) + 0.8 * intent[ids]
        p0, p1 = expit(base), expit(base + flow.lift)
        bought = rng.random(n) < np.where(treated, p1, p0)
        mean_value = np.where(treated, flow.aov * flow.aov_multiplier, flow.aov)
        value = rng.lognormal(np.log(mean_value) - log_sd**2 / 2, log_sd)
        delay = rng.exponential(3.0, size=n) % window_days  # always inside the window

        opened = treated & (rng.random(n) < expit(-0.2 + 0.8 * intent[ids]))
        attributed = opened & bought & (delay <= attribution_days)

        assignments.append(
            pd.DataFrame(
                {
                    "profile_id": ids,
                    "flow": flow.name,
                    "arm": np.where(treated, "treatment", "control"),
                }
            )
        )
        events.append(_events(ids, flow.trigger, entered))
        # Some shoppers trigger the flow again. Analysis must use only the first entry.
        again = rng.random(n) < 0.15
        events.append(_events(ids[again], flow.trigger, entered[again] + 10.0))
        events.append(_events(ids[bought], ORDER, (entered + delay)[bought], value[bought]))
        truth.append(
            {
                "flow": flow.name,
                "entrants": n,
                "treated": int(treated.sum()),
                "true_per_shopper": float(np.mean(p1 * flow.aov * flow.aov_multiplier
                                                  - p0 * flow.aov)),
                "attributed_per_shopper": float(value[attributed].sum() / treated.sum()),
            }
        )

    log = pd.concat(events, ignore_index=True)
    log["profile_id"] = _profile_ids(log["profile_id"])
    groups = pd.concat(assignments, ignore_index=True)
    groups["profile_id"] = _profile_ids(groups["profile_id"])
    return Store(
        events=log.sort_values("time", ignore_index=True),
        assignments=groups,
        truth=pd.DataFrame(truth),
        as_of=START + pd.Timedelta(days=weeks * 7 + window_days),
    )


def random_flows(rng: np.random.Generator, n_flows: int = 6) -> tuple[FlowSpec, ...]:
    """Draw a plausible small brand. About a quarter of flows do nothing at all."""
    return tuple(
        FlowSpec(
            name=f"Flow {i + 1}",
            weekly_entrants=int(rng.integers(80, 700)),
            base_rate=float(rng.uniform(0.015, 0.12)),
            lift=0.0 if rng.random() < 0.25 else float(rng.normal(0.15, 0.2)),
            aov=float(rng.uniform(40, 120)),
            aov_multiplier=float(rng.choice([1.0, 1.0, 0.9, 0.8])),
        )
        for i in range(n_flows)
    )


def _events(ids, metric: str, days, value=np.nan) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "profile_id": ids,
            "metric": metric,
            "time": START + pd.to_timedelta(days, unit="D"),
            "value": value,
        }
    )


def _profile_ids(ids: pd.Series) -> pd.Series:
    return "synthetic-" + ids.astype(int).astype(str)
