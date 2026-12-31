"""Add a randomized holdout to the front of a Klaviyo flow.

Klaviyo does the randomizing, so no server of ours sits between a shopper and a message:

    trigger -> already control? --yes--> end
                    | no
               already treatment, OR lucky in the random draw?
                    | yes                        | no
               stamp "treatment"            stamp "control"
                    |                            |
               original flow                    end

Checking the stamp first keeps a shopper in the same group if they enter again. Only one path leads
into the original flow, because the API spec doesn't say whether branches may rejoin.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

# Copying one of these would nest an experiment in ours, or isn't confirmed to survive a copy.
UNSUPPORTED = {"ab-test", "content-experiment", "action-output-split", "internal-service"}
PREFIX = "liftlab-"


def assignment_property(flow_key: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", flow_key):
        raise ValueError("flow_key may only contain letters, digits and underscores")
    return f"liftlab_{flow_key}"


def custom_property(name: str) -> str:
    """Klaviyo's way of naming a custom property. The API rejects a bare name."""
    return f"properties['{name}']"


def add_holdout(definition: dict[str, Any], flow_key: str, holdout_percent: int) -> dict[str, Any]:
    """Return a new draft flow definition. The input is not modified."""
    if not 1 <= holdout_percent <= 50:
        raise ValueError("holdout_percent must be between 1 and 50")
    prop = assignment_property(flow_key)
    new = copy.deepcopy(definition)
    actions, entry = new.get("actions") or [], new.get("entry_action_id")
    ids = {a.get("id") or a.get("temporary_id") for a in actions}
    if not actions or entry not in ids:
        raise ValueError("flow has no usable starting action")
    tagged = any(str(i).startswith(PREFIX) for i in ids) or f"'{prop}'" in str(actions)
    if tagged or read_holdout(definition):
        raise ValueError("flow already has a Lift Lab holdout")
    blocked = sorted({a["type"] for a in actions} & UNSUPPORTED)
    if blocked:
        raise ValueError(f"flow uses steps that can't be copied: {', '.join(blocked)}")

    for action in actions:
        # A new flow must name its actions with temporary_id. Links keep pointing at the same value.
        action["temporary_id"] = action.pop("id", None) or action["temporary_id"]
        if "status" in (action.get("data") or {}):
            action["data"]["status"] = "draft"
        # The original email's ID can't be reused. Klaviyo gives the copy its own.
        ((action.get("data") or {}).get("message") or {}).pop("id", None)

    new["actions"] = [
        _split("is-control", [_has(prop, "control")], yes=None, no="draw"),
        _split(
            "draw",
            [_has(prop, "treatment"),
             {"type": "profile-sample", "percentage": 100 - holdout_percent}],
            yes="mark-treatment",
            no="mark-control",
        ),
        _stamp("mark-treatment", prop, "treatment", then=entry),
        _stamp("mark-control", prop, "control", then=None),
        *actions,
    ]
    new["entry_action_id"] = PREFIX + "is-control"
    return new


@dataclass(frozen=True)
class Holdout:
    """What a flow definition says about its own Lift Lab test."""

    flow_key: str
    percent: int
    trigger_metric_id: str | None


def read_holdout(definition: dict[str, Any]) -> Holdout | None:
    """Recognize a flow made by `add_holdout`. Klaviyo itself is our record of which tests exist.

    Klaviyo replaces our action names when it saves a flow, so look at the structure instead.
    """
    actions = {a.get("id") or a.get("temporary_id"): a for a in definition.get("actions") or []}
    first = actions.get(definition.get("entry_action_id"))
    draw = actions.get(((first or {}).get("links") or {}).get("next_if_false"))
    if not draw or draw["type"] != "conditional-split":
        return None
    percent = key = None
    for group in draw["data"]["profile_filter"]["condition_groups"]:
        for condition in group["conditions"]:
            if condition["type"] == "profile-sample":
                percent = 100 - condition["percentage"]
            elif condition["type"] == "profile-property":
                match = re.fullmatch(r"properties\['liftlab_(\w+)'\]", condition["property"])
                key = match and match.group(1)
    if percent is None or not key:
        return None
    trigger = definition["triggers"][0]
    return Holdout(key, percent, trigger.get("id") if trigger["type"] == "metric" else None)


def _has(prop: str, value: str) -> dict[str, Any]:
    return {
        "type": "profile-property",
        "property": custom_property(prop),
        "filter": {"type": "string", "operator": "equals", "value": value},
    }


def _split(name: str, any_of: list[dict], yes: str | None, no: str | None) -> dict[str, Any]:
    return {
        "temporary_id": PREFIX + name,
        "type": "conditional-split",
        "links": {
            "next_if_true": PREFIX + yes if yes else None,
            "next_if_false": PREFIX + no if no else None,
        },
        # Conditions within one group are treated as OR.
        "data": {"profile_filter": {"condition_groups": [{"conditions": any_of}]}},
    }


def _stamp(name: str, prop: str, value: str, then: str | None) -> dict[str, Any]:
    return {
        "temporary_id": PREFIX + name,
        "type": "update-profile",
        "links": {"next": then},
        "data": {
            "profile_operations": [
                {
                    "operator": "create",
                    "property_type": "string",
                    "property_key": custom_property(prop),
                    "property_value": value,
                }
            ],
            "status": "draft",
        },
    }
