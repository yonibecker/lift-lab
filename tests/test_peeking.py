import pandas as pd
import pytest

from liftlab.benchmark import score_peeking
from liftlab.decide import Verdict


def test_acting_early_is_scored_against_waiting():
    rows = [
        (0, "works", 1.0, Verdict.KEEP, 4, Verdict.KEEP),
        (0, "useless", 0.0, Verdict.KEEP, 2, Verdict.KEEP_TESTING),
        (0, "harmful", -1.0, None, None, Verdict.KEEP_TESTING),
    ]
    columns = ["store", "flow", "truth", "first", "week", "final"]
    scores = score_peeking(pd.DataFrame(rows, columns=columns))
    assert scores["wait_wrong_among_decided"] == 0
    assert scores["peek_wrong_among_decided"] == pytest.approx(0.5)
    assert scores["wait_false_alarms_on_useless_flows"] == 0
    assert scores["peek_false_alarms_on_useless_flows"] == 1
    assert scores["peek_median_week"] == 3
