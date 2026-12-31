import ast
import copy
import random

import pytest

from liftlab.klaviyo.flow_builder import Holdout, add_holdout, read_holdout

FLOW = {
    "triggers": [{"type": "metric", "id": "M1"}],
    "profile_filter": None,
    "entry_action_id": "11",
    "actions": [
        {"id": "11", "type": "time-delay", "links": {"next": "12"},
         "data": {"unit": "hours", "value": 4}},
        {"id": "12", "type": "send-email", "links": {"next": None},
         "data": {"message": {"id": "MSG1", "template_id": "T1"}, "status": "live"}},
    ],
}


def walk(flow, profile, rng):
    """Tiny interpreter for the holdout steps. Returns True if the original flow is reached."""
    actions = {a["temporary_id"]: a for a in flow["actions"]}
    step = flow["entry_action_id"]
    while step and step.startswith("liftlab-"):
        action = actions[step]
        if action["type"] == "update-profile":
            op = action["data"]["profile_operations"][0]
            profile[op["property_key"][12:-2]] = op["property_value"]
            step = action["links"]["next"]
            continue
        [group] = action["data"]["profile_filter"]["condition_groups"]
        hit = any(
            rng.random() * 100 < c["percentage"] if c["type"] == "profile-sample"
            else profile.get(c["property"][12:-2]) == c["filter"]["value"]
            for c in group["conditions"]
        )
        step = action["links"]["next_if_true" if hit else "next_if_false"]
    return step == "11"


def test_split_matches_the_stamp_and_requested_share():
    flow, rng = add_holdout(FLOW, "cart", 30), random.Random(0)
    controls = 0
    for _ in range(5000):
        profile = {}
        reached = walk(flow, profile, rng)
        assert reached == (profile["liftlab_cart"] == "treatment")
        controls += not reached
    assert 0.27 < controls / 5000 < 0.33


def test_group_never_changes_on_reentry():
    flow, rng = add_holdout(FLOW, "cart", 30), random.Random(1)
    for _ in range(500):
        profile = {}
        first = walk(flow, profile, rng)
        assert all(walk(flow, profile, rng) == first for _ in range(5))


def test_everything_is_draft_and_input_is_untouched():
    before = copy.deepcopy(FLOW)
    flow = add_holdout(FLOW, "cart", 30)
    assert before == FLOW
    assert {a["data"]["status"] for a in flow["actions"] if "status" in a["data"]} == {"draft"}
    assert all("id" not in a for a in flow["actions"])
    assert flow["actions"][-1]["data"]["message"] == {"template_id": "T1"}


def test_only_one_link_leads_into_the_original_flow():
    flow = add_holdout(FLOW, "cart", 30)
    assert sum("11" in a["links"].values() for a in flow["actions"]) == 1


def test_rejects_unsafe_input():
    with pytest.raises(ValueError, match="already"):
        add_holdout(add_holdout(FLOW, "cart", 30), "cart", 30)
    with pytest.raises(ValueError, match="between"):
        add_holdout(FLOW, "cart", 80)
    with pytest.raises(ValueError, match="letters"):
        add_holdout(FLOW, "x'] or", 30)
    nested = copy.deepcopy(FLOW)
    nested["actions"][0]["type"] = "ab-test"
    with pytest.raises(ValueError, match="ab-test"):
        add_holdout(nested, "cart", 30)


def test_recognizes_its_own_tests_after_klaviyo_renames_the_steps():
    assert read_holdout(FLOW) is None
    assert read_holdout({"triggers": [], "actions": [], "entry_action_id": None}) is None
    saved = str(add_holdout(FLOW, "cart", 30)).replace("temporary_id", "id")
    for number, name in enumerate(["is-control", "draw", "mark-treatment", "mark-control"]):
        saved = saved.replace(f"liftlab-{name}", str(900 + number))
    saved = ast.literal_eval(saved)
    assert read_holdout(saved) == Holdout("cart", 30, "M1")
    with pytest.raises(ValueError, match="already"):
        add_holdout(saved, "other", 30)
