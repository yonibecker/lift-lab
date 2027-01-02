"""Everything the dashboard shows, computed in one place and free of any UI code."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from liftlab.benchmark import experiments_for
from liftlab.decide import Verdict, decide
from liftlab.klaviyo.client import Klaviyo, KlaviyoError
from liftlab.klaviyo.sync import (
    SEED_FLOWS,
    FlowInfo,
    flow_key,
    pull_assignments,
    pull_events,
)
from liftlab.measure import Experiment, shopper_outcomes, summarize
from liftlab.model import LiftModel
from liftlab.simulate import DEMO_FLOWS, ORDER, START, simulate_store

ModelFor = Callable[[int], LiftModel]  # number of flows -> compiled model


@dataclass
class Result:
    """Dollar amounts are totals over the shoppers who got the flow.

    Ranges are 80% ranges, so a range that excludes zero matches the 90%-sure rule for a verdict:
    each side of the range leaves out 10%.
    """

    flow: str
    caused: float
    low: float
    high: float
    verdict: str
    advice: str
    holdout_cost_per_week: float
    attributed: float | None = None
    truth: float | None = None


@dataclass
class Report:
    results: list[Result]
    low: float  # all flows together
    caused: float
    high: float


@dataclass
class LiveTest:
    id: str
    name: str
    status: str
    holdout_percent: int
    treatment: int  # shoppers assigned so far
    control: int
    measured: int  # shoppers whose sales window has finished
    first_result: str | None  # when the first window finishes
    result: Result | None


def simulated_report(model_for: ModelFor, *, weeks: int, holdout: float, seed: int = 0) -> Report:
    store = simulate_store(DEMO_FLOWS, weeks=weeks, holdout=holdout, seed=seed)
    summary = summarize(
        store.events, store.assignments, experiments_for(DEMO_FLOWS, holdout), store.as_of
    )
    report = _report(model_for, summary, weeks)
    truth = store.truth.set_index("flow")
    for r in report.results:
        t = truth.loc[r.flow]
        r.attributed = float(t["attributed_per_shopper"] * t["treated"])
        r.truth = float(t["true_per_shopper"] * t["treated"])
    return report


def live_tests(
    model_for: ModelFor, client: Klaviyo, flows: list[FlowInfo], *, window_days: int,
    now: pd.Timestamp,
) -> list[LiveTest]:
    """Measure every Lift Lab test in the account, using data read from Klaviyo."""
    tests = [f for f in flows if f.holdout and f.holdout.trigger_metric_id]
    if not tests:
        return []
    order_metric = client.metric_ids().get(ORDER)
    triggers = {f.holdout.trigger_metric_id for f in tests}
    wanted = sorted(triggers | ({order_metric} if order_metric else set()))
    events = pull_events(client, wanted, min(_start(f) for f in tests))
    groups = pull_assignments(client, [f.holdout.flow_key for f in tests])

    experiments, weeks, views = [], {}, []
    for flow in tests:
        key = flow.holdout.flow_key
        # A shopper's first trigger can predate the test going live. That affects both groups alike,
        # so it can hide some of the effect but can't favor one group.
        experiment = Experiment(
            key, flow.holdout.trigger_metric_id, _start(flow), flow.holdout.percent / 100,
            window_days,
        )
        measured = shopper_outcomes(events, groups, experiment, now, order_metric or "")
        entries = events[(events["metric"] == experiment.trigger_metric)
                         & (events["time"] >= experiment.start)
                         & events["profile_id"].isin(groups.loc[groups["flow"] == key,
                                                                "profile_id"])]["time"]
        arms = groups.loc[groups["flow"] == key, "arm"].value_counts()
        ready = entries.min() + pd.Timedelta(days=window_days) if len(entries) else None
        views.append(
            LiveTest(
                flow.id, flow.name, flow.status, flow.holdout.percent,
                int(arms.get("treatment", 0)), int(arms.get("control", 0)), len(measured),
                ready.isoformat() if ready is not None else None, None,
            )
        )
        if measured["arm"].nunique() == 2:
            experiments.append(experiment)
            days = (measured["entered"].max() - measured["entered"].min()).days
            weeks[key] = max(1.0, days / 7)
    if not experiments:
        return views

    summary = summarize(events, groups, experiments, now, order_metric or "")
    report = _report(model_for, summary, pd.Series(weeks))
    by_key = {r.flow: r for r in report.results}
    attributed = _attributed(client, tests, order_metric, now)
    for flow, view in zip(tests, views, strict=True):
        view.result = by_key.get(flow.holdout.flow_key)
        if view.result:
            view.result.attributed = attributed.get(flow.id)
    return views


def _start(flow: FlowInfo) -> pd.Timestamp:
    # The seeded examples are the one case where history is older than the flow.
    seeded = {flow_key(f.name) for f in SEED_FLOWS}
    return START if flow.holdout.flow_key in seeded else flow.created


def _attributed(
    client: Klaviyo, tests: list[FlowInfo], order_metric: str | None, now: pd.Timestamp
) -> dict[str, float]:
    if not order_metric:
        return {}
    since = max(min(f.created for f in tests), now - pd.Timedelta(days=364))
    try:
        return client.attributed_sales(
            [f.id for f in tests], order_metric, since.isoformat(), now.isoformat()
        )
    except KlaviyoError:
        # Reporting allows only 2 calls a minute. The comparison is a bonus, so carry on without it.
        return {}


def _report(
    model_for: ModelFor, summary: pd.DataFrame, weeks: float | pd.Series
) -> Report:
    flows = list(dict.fromkeys(summary["flow"]))
    posterior = model_for(len(flows)).fit(summary)
    decided = decide(posterior, summary, weeks)
    treated = summary[summary["arm"] == "treatment"].set_index("flow")["shoppers"]
    dollars = posterior.draws * treated.loc[flows].to_numpy()
    low, high = np.quantile(dollars, [0.1, 0.9], axis=0)
    results = [
        Result(
            flow=row.Index, caused=float(dollars[:, i].mean()), low=float(low[i]),
            high=float(high[i]), verdict=str(row.verdict), advice=advice(row),
            holdout_cost_per_week=float(row.holdout_cost_per_week),
        )
        for i, row in enumerate(decided.itertuples())
    ]
    total = dollars.sum(axis=1)
    return Report(
        results, float(np.quantile(total, 0.1)), float(total.mean()), float(np.quantile(total, 0.9))
    )


def advice(row) -> str:
    # Round down, so 89.7% never reads as meeting the 90% bar.
    sure = f"{math.floor(100 * max(row.p_positive, 1 - row.p_positive))}%"
    match row.verdict:
        case Verdict.KEEP:
            return f"{sure} sure this flow makes you money. Keep it on."
        case Verdict.STOP:
            return f"{sure} sure this flow loses you money. Turn it off or rework the offer."
        case Verdict.KEEP_TESTING:
            weeks = max(1, math.ceil(row.extra_weeks))
            unit = "week" if weeks == 1 else "weeks"
            return f"Too early to call. Test for roughly {weeks} more {unit}."
        case Verdict.NO_CLEAR_EFFECT:
            return "Any effect is too small to see. Even 6 more months may not settle it."
        case _:
            return "The random split looks wrong, so these numbers can't be trusted."


def to_json(value: Report | list[LiveTest]) -> Any:
    return asdict(value) if isinstance(value, Report) else [asdict(v) for v in value]
