import pandas as pd
import pytest
from fastapi.testclient import TestClient

from liftlab.klaviyo.client import KlaviyoError
from liftlab.klaviyo.sync import FlowInfo
from liftlab.web import server

OURS = {"X-Lift-Lab": "1"}
FLOW = FlowInfo(
    "F1", "Cart", "live", pd.Timestamp("2026-10-01", tz="UTC"),
    {"actions": [{"type": "send-email", "data": {"message": {"from_email": "owner@shop.test"}}}]},
    None,
)


@pytest.fixture
def web(monkeypatch):
    server._cache.clear()
    monkeypatch.setattr(server, "get_client", lambda: None)
    monkeypatch.setattr(server, "list_flows", lambda _: [FLOW])
    return TestClient(server.app)


def test_page_loads(web):
    assert "Lift Lab" in web.get("/").text
    assert web.get("/app.js").status_code == 200


def test_flow_list_never_exposes_the_owners_email(web):
    response = web.get("/api/flows")
    assert response.json() == [{"id": "F1", "name": "Cart", "status": "live", "blocked_by": []}]


def test_other_websites_cannot_create_flows(web, monkeypatch):
    created = []
    monkeypatch.setattr(
        server, "create_holdout_copy", lambda _, flow, percent: created.append(percent) or "F2"
    )
    body = {"flow_id": "F1", "holdout_percent": 30}
    assert web.post("/api/tests", json=body).status_code == 403
    assert web.get("/api/flows", headers={"Host": "evil.test"}).status_code == 400
    assert web.post("/api/tests", json=body | {"holdout_percent": 99}, headers=OURS).is_error
    assert web.post("/api/tests", json=body | {"flow_id": "x"}, headers=OURS).status_code == 404
    assert created == []
    assert web.post("/api/tests", json=body, headers=OURS).json() == {"id": "F2"}
    assert created == [30]


def test_klaviyo_problems_become_readable_messages(web, monkeypatch):
    def fail(_):
        raise KlaviyoError("Set KLAVIYO_API_KEY")

    monkeypatch.setattr(server, "list_flows", fail)
    response = web.get("/api/tests")
    assert response.status_code == 502 and "KLAVIYO_API_KEY" in response.json()["detail"]


def test_accepts_the_choices_the_page_offers(web, monkeypatch):
    monkeypatch.setattr(server, "simulated_report", lambda *_, **options: options)
    monkeypatch.setattr(server, "live_tests", lambda *_, **options: options)
    monkeypatch.setattr(server, "to_json", lambda options: {k: str(v) for k, v in options.items()})
    page = web.get("/api/demo?weeks=26&holdout=20").json()
    assert page == {"weeks": "26", "holdout": "0.2"}
    assert web.get("/api/tests?window_days=7").json()["window_days"] == "7"
    assert web.get("/api/demo?weeks=5").status_code == 422
