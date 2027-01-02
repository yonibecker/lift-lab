"""Turn a posterior into advice a shop owner can act on."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import pandas as pd

from liftlab.model import Posterior

CONFIDENT = 0.90
Z_CONFIDENT = 1.2816  # one-sided 90%
MAX_EXTRA_WEEKS = 26


class Verdict(StrEnum):
    KEEP = "KEEP"
    STOP = "STOP"
    KEEP_TESTING = "KEEP_TESTING"
    NO_CLEAR_EFFECT = "NO_CLEAR_EFFECT"
    BROKEN_SPLIT = "BROKEN_SPLIT"


def decide(posterior: Posterior, summary: pd.DataFrame, weeks: float | pd.Series) -> pd.DataFrame:
    """One row per flow: estimate, 90% interval, verdict, and what the holdout is costing."""
    table = posterior.table()
    weeks = pd.Series(weeks, index=table.index)  # one number for all flows, or one per flow
    held_out = summary[summary["arm"] == "control"].set_index("flow")
    table["extra_weeks"] = [
        _extra_weeks(m, s, w)
        for m, s, w in zip(table["estimate"], table["sd"], weeks, strict=True)
    ]
    table["verdict"] = [
        _verdict(row.p_positive, row.extra_weeks, held_out.loc[flow, "split_p"])
        for flow, row in table.iterrows()
    ]
    # Sales given up each week by not messaging the held-out group (zero if the flow doesn't help).
    table["holdout_cost_per_week"] = (
        table["estimate"].clip(lower=0) * held_out["shoppers"] / weeks
    )
    return table


def _extra_weeks(mean: float, sd: float, weeks: float) -> float:
    """Rough forecast: uncertainty shrinks with the square root of time, estimate stays put."""
    if mean == 0:
        return np.inf
    return max(0.0, weeks * ((Z_CONFIDENT * sd / abs(mean)) ** 2 - 1))


def _verdict(p_positive: float, extra_weeks: float, split_p: float) -> Verdict:
    if not split_p >= 0.001:  # also catches NaN, meaning no shoppers at all
        return Verdict.BROKEN_SPLIT
    if p_positive >= CONFIDENT:
        return Verdict.KEEP
    if p_positive <= 1 - CONFIDENT:
        return Verdict.STOP
    if extra_weeks > MAX_EXTRA_WEEKS:
        return Verdict.NO_CLEAR_EFFECT
    return Verdict.KEEP_TESTING
