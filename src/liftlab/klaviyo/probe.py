"""Check how Klaviyo really treats our holdout, using flows that contain no messages.

Two probe flows share a trigger. Each has the standard holdout, followed by one step that stamps
"reached" on the shopper. After a person turns them on, we send synthetic shoppers through and
compare what happened with what the design predicts.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy.stats import binomtest, fisher_exact

from liftlab.klaviyo.client import Klaviyo
from liftlab.klaviyo.flow_builder import add_holdout, assignment_property, custom_property

TRIGGER = "Lift Lab Probe Entry"
KEYS = ("probe_a", "probe_b")
HOLDOUT = 40
N_SHOPPERS = 200


def probe_definition(metric_id: str, key: str) -> dict[str, Any]:
    reached = {
        "id": "reached",
        "type": "update-profile",
        "links": {"next": None},
        "data": {
            "profile_operations": [
                {
                    "operator": "create",
                    "property_type": "string",
                    "property_key": custom_property(f"{key}_reached"),
                    "property_value": "yes",
                }
            ],
            "status": "draft",
        },
    }
    original = {
        "triggers": [{"type": "metric", "id": metric_id}],
        "profile_filter": None,
        "entry_action_id": "reached",
        "actions": [reached],
    }
    return add_holdout(original, key, HOLDOUT)


def shoppers(round_name: str, now: pd.Timestamp) -> list[dict[str, Any]]:
    """Entry events for one round.

    Each entry resets "reached" to "no". It can only become "yes" again if the shopper really goes
    through the flow, so a blocked re-entry can't be mistaken for a stable group.
    """
    reset = {f"{key}_reached": "no" for key in KEYS}
    return [
        {
            "external_id": f"liftlab-synthetic-{i}",
            "properties": {"synthetic": True, "probe_round": round_name, **reset},
            "events": [
                {"metric": TRIGGER, "time": now.isoformat(), "unique_id": f"{round_name}-{i}"}
            ],
        }
        for i in range(N_SHOPPERS)
    ]


def snapshot(client: Klaviyo) -> pd.DataFrame:
    """Group and "reached" stamps for every shopper who has gone through a probe."""
    columns = [c for k in KEYS for c in (assignment_property(k), f"{k}_reached")]
    columns.append("probe_round")
    rows = {}
    params = {"fields[profile]": "properties", "page[size]": 100}
    for profile in client.pages("profiles", params):
        properties = profile["attributes"]["properties"] or {}
        if any(c in properties for c in columns):
            rows[profile["id"]] = [properties.get(c) for c in columns]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def finished(now: pd.DataFrame, round_name: str | None = None) -> bool:
    """True once every shopper has a group in both flows and has had their final stamp.

    With `round_name`, also require that everyone's latest entry belongs to that round.
    """
    if len(now) < N_SHOPPERS:
        return False
    if round_name is not None and not (now["probe_round"] == round_name).all():
        return False
    arms = now[[assignment_property(k) for k in KEYS]]
    reached = now[[f"{k}_reached" for k in KEYS]]
    waiting = (arms == "treatment").to_numpy() & (reached != "yes").to_numpy()
    return bool(arms.notna().all().all() and not waiting.any())


def report(now: pd.DataFrame, before: pd.DataFrame | None = None) -> dict[str, bool]:
    """Pass or fail for each design assumption."""
    checks: dict[str, bool] = {}
    for key in KEYS:
        arm, reached = now[assignment_property(key)], now[f"{key}_reached"]
        checks[f"{key}: every shopper has a group"] = len(now) > 0 and arm.notna().all()
        checks[f"{key}: only treatment reaches the flow"] = bool(
            ((arm == "treatment") == (reached == "yes")).all()
        )
        n_control = int((arm == "control").sum())
        checks[f"{key}: split is close to {HOLDOUT}% held out"] = (
            binomtest(n_control, len(now), HOLDOUT / 100).pvalue > 0.001 if len(now) else False
        )
    a, b = (now[assignment_property(k)] for k in KEYS)
    table = pd.crosstab(a, b).reindex(
        index=["control", "treatment"], columns=["control", "treatment"], fill_value=0
    )
    checks["the two flows randomize independently"] = bool(fisher_exact(table).pvalue > 0.001)
    if before is not None:
        columns = [assignment_property(k) for k in KEYS]
        same = now[columns].reindex(before.index).eq(before[columns]).all().all()
        checks["groups did not change on re-entry"] = bool(len(before) > 0 and same)
    return {name: bool(ok) for name, ok in checks.items()}
