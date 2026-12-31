"""Move data between Klaviyo and the tables used by `measure.py`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from liftlab.klaviyo.client import Klaviyo
from liftlab.klaviyo.flow_builder import (
    Holdout,
    add_holdout,
    assignment_property,
    read_holdout,
)
from liftlab.simulate import START, FlowSpec, Store, simulate_store

# A store small enough for a free Klaviyo account (250 active profiles). It proves the connection
# works; it is far too small to prove anything about lift.
SEED_FLOWS = (
    FlowSpec("Abandoned Cart", 12, 0.25, 0.8),
    FlowSpec("Win-back", 10, 0.15, 0.0),
    FlowSpec("VIP Coupon", 10, 0.35, 0.05, aov=90.0, aov_multiplier=0.75),
)
SEED_WEEKS, SEED_HOLDOUT = 12, 0.4
SEED_AS_OF = START + pd.Timedelta(days=SEED_WEEKS * 7 + 14)


def seed_store() -> Store:
    return simulate_store(
        SEED_FLOWS, weeks=SEED_WEEKS, holdout=SEED_HOLDOUT, n_profiles=200, seed=7
    )


def flow_key(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower())


def pull_events(client: Klaviyo, metrics: list[str], since: pd.Timestamp) -> pd.DataFrame:
    ids = client.metric_ids()
    missing = [m for m in metrics if m not in ids]
    if missing:
        raise ValueError(f"these metrics are not in the Klaviyo account: {', '.join(missing)}")
    rows = []
    for name in metrics:
        params = {
            "filter": f'equals(metric_id,"{ids[name]}"),'
            f"greater-or-equal(datetime,{since.strftime('%Y-%m-%dT%H:%M:%SZ')})",
            "fields[event]": "datetime,event_properties",
            "page[size]": 1000,
        }
        for event in client.pages("events", params):
            attributes = event["attributes"]
            rows.append(
                (
                    event["relationships"]["profile"]["data"]["id"],
                    name,
                    attributes["datetime"],
                    (attributes["event_properties"] or {}).get("$value"),
                )
            )
    log = pd.DataFrame(rows, columns=["profile_id", "metric", "time", "value"])
    return log.assign(
        time=pd.to_datetime(log["time"], utc=True, format="ISO8601"),
        value=pd.to_numeric(log["value"]),
    )


def pull_assignments(client: Klaviyo, flows: list[str]) -> pd.DataFrame:
    rows = []
    # Only custom properties are requested, so names and emails never leave Klaviyo.
    params = {"fields[profile]": "properties", "page[size]": 100}
    for profile in client.pages("profiles", params):
        properties = profile["attributes"]["properties"] or {}
        for flow in flows:
            arm = properties.get(assignment_property(flow_key(flow)))
            if arm is not None:
                rows.append((profile["id"], flow, arm))
    return pd.DataFrame(rows, columns=["profile_id", "flow", "arm"])


@dataclass(frozen=True)
class FlowInfo:
    id: str
    name: str
    status: str
    created: pd.Timestamp
    definition: dict[str, Any]
    holdout: Holdout | None


def list_flows(client: Klaviyo) -> list[FlowInfo]:
    flows = []
    for flow in client.flows():
        definition = client.flow_definition(flow["id"])
        flows.append(
            FlowInfo(
                flow["id"], flow["name"], flow["status"], pd.Timestamp(flow["created"]),
                definition, read_holdout(definition),
            )
        )
    return flows


def count_groups(client: Klaviyo, keys: list[str]) -> pd.DataFrame:
    """Shoppers in each group so far, one row per test."""
    counts = {k: {"control": 0, "treatment": 0} for k in keys}
    params = {"fields[profile]": "properties", "page[size]": 100}
    for profile in client.pages("profiles", params):
        properties = profile["attributes"]["properties"] or {}
        for key in keys:
            arm = properties.get(assignment_property(key))
            if arm in counts[key]:
                counts[key][arm] += 1
    return pd.DataFrame.from_dict(counts, orient="index", columns=["control", "treatment"])


def create_holdout_copy(client: Klaviyo, flow: FlowInfo, percent: int) -> str:
    """Create a draft copy of `flow` with a holdout in front. The original is not changed."""
    # The flow ID keeps two flows with the same name from sharing one set of groups.
    key = f"{flow_key(flow.name)}_{flow.id.lower()}"
    definition = add_holdout(flow.definition, key, percent)
    return client.create_draft_flow(f"{flow.name} (Lift Lab {percent}% holdout)", definition)


def push_store(client: Klaviyo, store: Store) -> int:
    """Load a simulated store as history. Flows are never triggered. Returns the shopper count."""
    stamps: dict[str, dict[str, str]] = {}
    for row in store.assignments.itertuples():
        stamps.setdefault(row.profile_id, {})[assignment_property(flow_key(row.flow))] = row.arm
    shoppers = []
    for profile_id, events in store.events.groupby("profile_id"):
        shoppers.append(
            {
                "external_id": f"liftlab-{profile_id}",
                "properties": {"synthetic": True, **stamps.get(profile_id, {})},
                "events": [
                    {
                        "metric": e.metric,
                        "time": e.time.isoformat(),
                        "value": None if pd.isna(e.value) else round(e.value, 2),
                        "unique_id": f"{profile_id}-{e.Index}",
                    }
                    for e in events.itertuples()
                ],
            }
        )
    client.record_events(shoppers, backfill=True)
    return len(shoppers)
