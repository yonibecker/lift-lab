"""Everything the dashboard shows, computed in one place and free of any UI code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from liftlab.benchmark import experiments_for
from liftlab.decide import Verdict, decide
from liftlab.klaviyo.client import Klaviyo
from liftlab.klaviyo.sync import (
    SEED_AS_OF,
    SEED_FLOWS,
    SEED_HOLDOUT,
    SEED_WEEKS,
    pull_assignments,
    pull_events,
)
from liftlab.measure import summarize
from liftlab.model import LiftModel
from liftlab.simulate import DEMO_FLOWS, ORDER, START, simulate_store


@dataclass(frozen=True)
class Report:
    """Dollar columns are totals over shoppers who got the flow.

    Ranges are 80% ranges, so a range that excludes zero matches the 90%-sure rule for a verdict:
    each side of the range leaves out 10%.
    """

    table: pd.DataFrame  # index flow: caused, low, high, verdict, advice[, attributed, truth]
    total: tuple[float, float, float]  # low, middle, high for all flows together
    holdout_cost_per_week: float
    shoppers: int
    weeks: int


def simulated_report(model: LiftModel, *, weeks: int, holdout: float, seed: int) -> Report:
    store = simulate_store(DEMO_FLOWS, weeks=weeks, holdout=holdout, seed=seed)
    summary = summarize(
        store.events, store.assignments, experiments_for(DEMO_FLOWS, holdout), store.as_of
    )
    report = _report(model, summary, weeks)
    truth = store.truth.set_index("flow")
    report.table["attributed"] = truth["attributed_per_shopper"] * truth["treated"]
    report.table["truth"] = truth["true_per_shopper"] * truth["treated"]
    return report


def klaviyo_report(model: LiftModel, client: Klaviyo) -> Report:
    """Analyze the synthetic history that `liftlab seed` loaded into Klaviyo."""
    events = pull_events(client, [f.trigger for f in SEED_FLOWS] + [ORDER], START)
    groups = pull_assignments(client, [f.name for f in SEED_FLOWS])
    summary = summarize(events, groups, experiments_for(SEED_FLOWS, SEED_HOLDOUT), SEED_AS_OF)
    return _report(model, summary, SEED_WEEKS)


def _report(model: LiftModel, summary: pd.DataFrame, weeks: int) -> Report:
    posterior = model.fit(summary)
    decided = decide(posterior, summary, weeks)
    treated = summary[summary["arm"] == "treatment"].set_index("flow")["shoppers"]
    dollars = posterior.draws * treated.loc[posterior.flows].to_numpy()
    low, high = np.quantile(dollars, [0.1, 0.9], axis=0)
    table = pd.DataFrame(
        {"caused": dollars.mean(axis=0), "low": low, "high": high, "treated": treated},
        index=decided.index,
    ).join(decided[["p_positive", "verdict", "extra_weeks", "holdout_cost_per_week"]])
    table["advice"] = [advice(row) for row in table.itertuples()]
    total = dollars.sum(axis=1)
    return Report(
        table=table,
        total=(float(np.quantile(total, 0.1)), float(total.mean()), float(np.quantile(total, 0.9))),
        holdout_cost_per_week=float(decided["holdout_cost_per_week"].sum()),
        shoppers=int(summary["shoppers"].sum()),
        weeks=weeks,
    )


def advice(row) -> str:
    sure = f"{max(row.p_positive, 1 - row.p_positive):.0%}"
    match row.verdict:
        case Verdict.KEEP:
            return f"{sure} sure this flow makes you money. Keep it on."
        case Verdict.STOP:
            return f"{sure} sure this flow loses you money. Turn it off or rework the offer."
        case Verdict.KEEP_TESTING:
            weeks = max(1, round(row.extra_weeks))
            unit = "week" if weeks == 1 else "weeks"
            return f"Too early to call. Test for roughly {weeks} more {unit}."
        case Verdict.NO_CLEAR_EFFECT:
            return "No clear effect, and more than 6 more months of testing may not find one."
        case _:
            return "The random split looks wrong, so these numbers can't be trusted."
