import numpy as np
import pandas as pd
import pytest

from liftlab import report
from liftlab.klaviyo.flow_builder import Holdout
from liftlab.klaviyo.sync import FlowInfo
from liftlab.model import LiftModel

CREATED = pd.Timestamp("2026-10-01", tz="UTC")
MODELS = {}


def model_for(n):
    return MODELS.setdefault(n, LiftModel(n))


class FakeKlaviyo:
    def metric_ids(self):
        return {"Placed Order": "ORDER"}

    def attributed_sales(self, flow_ids, *_):
        return {"F-works": 999.0}


def flow(key, holdout=40):
    return FlowInfo(f"F-{key}", key, "live", CREATED, {}, Holdout(key, holdout, f"T-{key}"))


@pytest.fixture
def account(monkeypatch):
    """A test that clearly works, one too new to measure, and one with no shoppers."""
    rng = np.random.default_rng(0)
    events, groups = [], []
    for i in range(1000):
        arm = "control" if rng.random() < 0.4 else "treatment"
        entered = CREATED + pd.Timedelta(days=rng.uniform(0, 28))
        groups.append((f"P{i}", "works", arm))
        events.append((f"P{i}", "T-works", entered, np.nan))
        if rng.random() < (0.4 if arm == "treatment" else 0.1):
            events.append((f"P{i}", "ORDER", entered + pd.Timedelta(days=1), 50.0))
    groups.append(("P1", "new", "control"))
    events.append(("P1", "T-new", CREATED + pd.Timedelta(days=58), np.nan))
    log = pd.DataFrame(events, columns=["profile_id", "metric", "time", "value"])
    table = pd.DataFrame(groups, columns=["profile_id", "flow", "arm"])
    monkeypatch.setattr(report, "pull_events", lambda *_: log)
    monkeypatch.setattr(report, "pull_assignments", lambda *_: table)


def test_live_tests_report_each_stage(account):
    now = CREATED + pd.Timedelta(days=60)
    works, new, empty = report.live_tests(
        model_for, FakeKlaviyo(), [flow("works"), flow("new"), flow("empty")],
        window_days=14, now=now,
    )
    assert works.measured == 1000
    assert works.result.verdict == "KEEP"
    assert works.result.attributed == 999.0
    # About 600 treated shoppers gain 30 points of a $50 order each.
    assert works.result.caused == pytest.approx(0.3 * 50 * works.treatment, rel=0.3)
    assert new.result is None and new.measured == 0
    assert new.first_result.startswith("2026-12-12")
    assert empty.result is None and empty.first_result is None


def test_certainty_is_never_rounded_up_to_the_bar():
    row = type("Row", (), {"p_positive": 0.8999, "verdict": "KEEP"})
    assert report.advice(row).startswith("89%")
