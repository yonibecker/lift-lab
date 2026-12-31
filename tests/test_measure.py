import numpy as np
import pandas as pd
import pytest

from liftlab.measure import Experiment, shopper_outcomes, summarize

T0 = pd.Timestamp("2026-10-01", tz="UTC")
EXP = Experiment("Cart", "Started Checkout", T0, holdout=0.5, window_days=14)


def day(n):
    return T0 + pd.Timedelta(days=n)


def log(*rows):
    return pd.DataFrame(
        [(p, m, day(d), v) for p, m, d, v in rows],
        columns=["profile_id", "metric", "time", "value"],
    )


def groups(**arms):
    return pd.DataFrame([(p, "Cart", a) for p, a in arms.items()],
                        columns=["profile_id", "flow", "arm"])


def test_counts_only_orders_inside_the_first_window():
    events = log(
        ("a", "Placed Order", 0, 5.0),  # before entry
        ("a", "Started Checkout", 1, np.nan),
        ("a", "Placed Order", 3, 20.0),
        ("a", "Placed Order", 4, 10.0),
        ("a", "Started Checkout", 12, np.nan),  # re-entry must not extend the window
        ("a", "Placed Order", 16, 99.0),
        ("b", "Started Checkout", 2, np.nan),  # no purchase, still counted
    )
    out = shopper_outcomes(events, groups(a="treatment", b="control"), EXP, day(60))
    assert out.set_index("profile_id")["revenue"].to_dict() == {"a": 30.0, "b": 0.0}


def test_drops_unfinished_windows_and_unassigned_shoppers():
    events = log(*[(p, "Started Checkout", d, np.nan) for p, d in (("a", 1), ("b", 50), ("c", 1))])
    out = shopper_outcomes(events, groups(a="treatment", b="control"), EXP, day(60))
    assert list(out["profile_id"]) == ["a"]


def test_rejects_conflicting_assignments():
    twice = pd.concat([groups(a="treatment"), groups(a="control")])
    with pytest.raises(ValueError, match="more than one"):
        shopper_outcomes(log(("a", "Started Checkout", 1, np.nan)), twice, EXP, day(60))


def test_flags_a_broken_split():
    people = {f"p{i}": "treatment" for i in range(100)}
    events = log(*[(p, "Started Checkout", 1, np.nan) for p in people])
    assert summarize(events, groups(**people), [EXP], day(60))["split_p"].max() < 0.001
