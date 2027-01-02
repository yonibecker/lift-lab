"""Turn an event log and random assignments into the numbers the model needs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ARMS = ("control", "treatment")


@dataclass(frozen=True)
class Experiment:
    flow: str
    trigger_metric: str
    start: pd.Timestamp
    holdout: float
    window_days: int = 14


def shopper_outcomes(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
    experiment: Experiment,
    as_of: pd.Timestamp,
    order_metric: str = "Placed Order",
) -> pd.DataFrame:
    """One row per assigned shopper: arm, first entry, and revenue inside the outcome window.

    Everyone assigned is kept, whether or not they opened or received anything (intent to treat).
    """
    window = pd.Timedelta(days=experiment.window_days)
    groups = assignments.loc[assignments["flow"] == experiment.flow, ["profile_id", "arm"]]
    if groups["profile_id"].duplicated().any():
        raise ValueError(f"{experiment.flow}: a shopper has more than one assignment")
    if not groups["arm"].isin(ARMS).all():
        raise ValueError(f"{experiment.flow}: unknown arm, expected one of {ARMS}")

    is_entry = (events["metric"] == experiment.trigger_metric) & (
        events["time"] >= experiment.start
    )
    entered = events[is_entry].groupby("profile_id")["time"].min().rename("entered")
    shoppers = groups.merge(entered.reset_index(), on="profile_id")
    shoppers = shoppers[shoppers["entered"] + window <= as_of]

    orders = events.loc[events["metric"] == order_metric, ["profile_id", "time", "value"]]
    joined = orders.merge(shoppers[["profile_id", "entered"]], on="profile_id")
    inside = (joined["time"] >= joined["entered"]) & (joined["time"] < joined["entered"] + window)
    revenue = joined[inside].groupby("profile_id")["value"].sum()
    shoppers["revenue"] = shoppers["profile_id"].map(revenue).fillna(0.0)
    return shoppers.reset_index(drop=True)


def summarize(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
    experiments: list[Experiment],
    as_of: pd.Timestamp,
    order_metric: str = "Placed Order",
) -> pd.DataFrame:
    """Per flow and arm: shoppers, buyers, revenue, and log order value statistics."""
    rows = []
    for exp in experiments:
        shoppers = shopper_outcomes(events, assignments, exp, as_of, order_metric)
        n_control = int((shoppers["arm"] == "control").sum())
        split_p = (
            binomtest(n_control, len(shoppers), exp.holdout).pvalue if len(shoppers) else np.nan
        )
        for arm in ARMS:
            revenue = shoppers.loc[shoppers["arm"] == arm, "revenue"]
            logs = np.log(revenue[revenue > 0])
            rows.append(
                {
                    "flow": exp.flow,
                    "arm": arm,
                    "shoppers": len(revenue),
                    "buyers": len(logs),
                    "revenue": revenue.sum(),
                    "revenue_var": revenue.var() if len(revenue) > 1 else np.nan,
                    "log_mean": logs.mean() if len(logs) else 0.0,
                    "log_sse": ((logs - logs.mean()) ** 2).sum() if len(logs) else 0.0,
                    "split_p": split_p,
                }
            )
    return pd.DataFrame(rows)


def simple_difference(summary: pd.DataFrame) -> pd.DataFrame:
    """Textbook A/B estimate with a 90% interval, one flow at a time. The model's baseline."""
    t = summary[summary["arm"] == "treatment"].set_index("flow")
    c = summary[summary["arm"] == "control"].set_index("flow")
    estimate = t["revenue"] / t["shoppers"] - c["revenue"] / c["shoppers"]
    se = np.sqrt(t["revenue_var"] / t["shoppers"] + c["revenue_var"] / c["shoppers"])
    return pd.DataFrame(
        {"estimate": estimate, "low": estimate - 1.645 * se, "high": estimate + 1.645 * se}
    )
