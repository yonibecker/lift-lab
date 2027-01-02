import json

import httpx
import pandas as pd
import pytest

from liftlab.klaviyo.client import Klaviyo, KlaviyoError
from liftlab.klaviyo.probe import finished, probe_definition, report
from liftlab.klaviyo.sync import pull_assignments, pull_events, push_store
from liftlab.simulate import FlowSpec, simulate_store


def client(handler):
    return Klaviyo("test", transport=httpx.MockTransport(handler), sleep=lambda _: None)


def unreachable(request):
    raise AssertionError("no request should be made")


def test_follows_pages_and_retries_rate_limits():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        last = "page2" in str(request.url)
        following = None if last else "https://a.klaviyo.com/api/metrics?page2"
        return httpx.Response(
            200, json={"data": [{"id": str(last)}], "links": {"next": following}}
        )

    assert [d["id"] for d in client(handler).pages("metrics")] == ["False", "True"]
    assert calls[0].headers["Authorization"] == "Klaviyo-API-Key test"


def test_never_repeats_a_write_that_may_have_succeeded():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    with pytest.raises(KlaviyoError, match="503"):
        client(handler).create_draft_flow("x", {"actions": []})
    assert len(calls) == 1


def test_guard_rails():
    live = {"actions": [{"type": "send-email", "data": {"status": "live"}}]}
    with pytest.raises(KlaviyoError, match="refusing"):
        client(unreachable).create_draft_flow("x", live)
    real = [{"external_id": "customer-1", "events": []}]
    with pytest.raises(KlaviyoError, match="synthetic"):
        client(unreachable).record_events(real, backfill=True)
    with pytest.raises(KlaviyoError, match="another host"):
        list(client(unreachable).pages("https://evil.test/api/x"))


def test_store_is_sent_as_backfill_in_batches():
    sizes = []

    def handler(request):
        entries = json.loads(request.content)["data"]["attributes"]["events-bulk-create"]["data"]
        events = [e for x in entries for e in x["attributes"]["events"]["data"]]
        assert all(e["attributes"]["backfill"] is True for e in events)
        sizes.append(len(events))
        return httpx.Response(202)

    flows = (FlowSpec("Cart", 100, 0.2, 0.0),)
    store = simulate_store(flows, n_profiles=1200, seed=0)
    push_store(client(handler), store)
    assert sum(sizes) == len(store.events)
    assert max(sizes) <= 1000 and len(sizes) > 1


def test_pull_builds_the_tables_measure_expects():
    def handler(request):
        if request.url.path.endswith("/metrics"):
            data = [{"id": "M1", "attributes": {"name": "Placed Order"}}]
        elif request.url.path.endswith("/events"):
            assert 'equals(metric_id,"M1")' in request.url.params["filter"]
            data = [{
                "attributes": {"datetime": "2026-10-01T00:00:00+00:00",
                               "event_properties": {"$value": 12.5}},
                "relationships": {"profile": {"data": {"id": "P1"}}},
            }]
        else:
            data = [
                {"id": "P1", "attributes": {"properties": {"liftlab_my_flow": "control"}}},
                {"id": "P2", "attributes": {"properties": {}}},
            ]
        return httpx.Response(200, json={"data": data, "links": {"next": None}})

    api = client(handler)
    events = pull_events(api, ["M1"], pd.Timestamp("2026-09-01", tz="UTC"))
    assert events[["profile_id", "value"]].to_numpy().tolist() == [["P1", 12.5]]
    assert pull_assignments(api, ["my_flow"]).to_numpy().tolist() == [["P1", "my_flow", "control"]]


def test_probe_has_no_messages_and_report_catches_problems():
    types = {a["type"] for a in probe_definition("M1", "probe_a")["actions"]}
    assert types == {"conditional-split", "update-profile"}

    rows = []
    for i in range(200):
        a, b = i % 5 >= 2, (i // 5) % 5 >= 2
        rows.append([("control", "treatment")[a], "yes" if a else None,
                     ("control", "treatment")[b], "yes" if b else None])
    good = pd.DataFrame(rows, columns=["liftlab_probe_a", "probe_a_reached",
                                       "liftlab_probe_b", "probe_b_reached"])
    assert all(report(good, good).values())
    assert finished(good) and not finished(good.iloc[:4])
    assert not finished(good.assign(probe_a_reached=None))
    assert not finished(good.assign(probe_a_reached="no"))  # reset, but never re-entered
    assert not finished(good.assign(probe_round="round-1"), "round-2")
    bad = good.assign(probe_a_reached="yes")
    assert not report(bad)["probe_a: only treatment reaches the flow"]
    changed = good.assign(liftlab_probe_b="control")
    assert not report(changed, good)["groups did not change on re-entry"]
    assert not any(v for k, v in report(good.iloc[:0]).items() if "group" in k or "split" in k)


def test_label_replaces_only_our_own_tags():
    calls = []

    def handler(request):
        path = request.url.path.removeprefix("/api/")
        if request.method != "GET":
            calls.append((request.method, path))
            return httpx.Response(201, json={"data": {"id": "T-keep"}})
        data = {
            "tags": [{"id": "T-stop", "attributes": {"name": "Lift Lab: Stop"}}],
            "flows/F1/relationships/tags": [{"id": "T-stop"}, {"id": "T-theirs"}],
        }[path]
        return httpx.Response(200, json={"data": data, "links": {"next": None}})

    client(handler).set_flow_label("F1", "Lift Lab: Keep", "Lift Lab: ")
    assert calls == [
        ("POST", "tags"),
        ("POST", "tags/T-keep/relationships/flows"),
        ("DELETE", "tags/T-stop/relationships/flows"),
    ]


def test_ambiguous_metric_names_are_left_out():
    def handler(_):
        names = ["Placed Order", "Placed Order", "Started Checkout"]
        data = [{"id": str(i), "attributes": {"name": n}} for i, n in enumerate(names)]
        return httpx.Response(200, json={"data": data, "links": {"next": None}})

    assert client(handler).metric_ids() == {"Started Checkout": "2"}
