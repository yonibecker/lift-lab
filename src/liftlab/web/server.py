"""Local web server: a small JSON API plus a static page. Start it with `liftlab dashboard`."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from liftlab.decide import Verdict
from liftlab.klaviyo.client import Klaviyo, KlaviyoError, load_key
from liftlab.klaviyo.flow_builder import UNSUPPORTED
from liftlab.klaviyo.sync import create_holdout_copy, list_flows
from liftlab.model import LiftModel
from liftlab.report import live_tests, simulated_report, to_json

LABELS = {
    Verdict.KEEP: "Keep",
    Verdict.STOP: "Stop",
    Verdict.KEEP_TESTING: "Keep testing",
    Verdict.NO_CLEAR_EFFECT: "No clear effect",
    Verdict.BROKEN_SPLIT: "Check the split",
}
TAG_FAMILY = "Lift Lab: "
Weeks = IntEnum("Weeks", {f"W{n}": n for n in (4, 8, 12, 26, 52)})
Percent = IntEnum("Percent", {f"P{n}": n for n in (10, 20, 30, 40, 50)})
Window = IntEnum("Window", {f"D{n}": n for n in (1, 3, 7, 14, 30)})

app = FastAPI(title="Lift Lab", docs_url=None, redoc_url=None, openapi_url=None)
# Rejects requests addressed to any other host name, so a hostile site can't reach this server
# by pointing its own domain at 127.0.0.1.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

_lock = threading.RLock()
_cache: dict[Any, tuple[float, Any]] = {}


def cached(key: Any, seconds: float, compute: Callable[[], Any]) -> Any:
    """One computation at a time, so two open tabs don't compile the model or call Klaviyo twice."""
    with _lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < seconds:
            return hit[1]
        value = compute()
        _cache[key] = (time.monotonic(), value)
        return value


def forget_klaviyo() -> None:
    with _lock:
        for key in [k for k in _cache if k[0] in ("flows", "tests")]:
            del _cache[key]


@lru_cache
def model_for(n_flows: int) -> LiftModel:
    return LiftModel(n_flows)


@lru_cache
def get_client() -> Klaviyo:
    return Klaviyo(load_key())


def own_page_only(x_lift_lab: Annotated[str | None, Header()] = None) -> None:
    """Browsers won't let another website add a custom header without permission we never give."""
    if x_lift_lab != "1":
        raise HTTPException(403, "This action must come from the Lift Lab page.")


@app.exception_handler(KlaviyoError)
@app.exception_handler(ValueError)
def explain(_: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=502)


@app.get("/api/demo")
def demo(weeks: Weeks = Weeks.W12, holdout: Percent = Percent.P30):
    return cached(
        ("demo", weeks, holdout), float("inf"),
        lambda: to_json(simulated_report(model_for, weeks=int(weeks), holdout=holdout / 100)),
    )


def _flows():
    return cached(("flows",), 300, lambda: list_flows(get_client()))


@app.get("/api/flows")
def flows():
    """Flows that could be tested. Only names and status: definitions contain sender emails."""
    return [
        {
            "id": f.id,
            "name": f.name,
            "status": f.status,
            "blocked_by": sorted({a["type"] for a in f.definition["actions"]} & UNSUPPORTED),
        }
        for f in _flows()
        if not f.holdout and f.definition.get("actions")
    ]


def _tests(window_days: int):
    now = pd.Timestamp.now(tz="UTC").floor("s")
    return cached(
        ("tests", window_days), 300,
        lambda: live_tests(model_for, get_client(), _flows(), window_days=window_days, now=now),
    )


@app.get("/api/tests")
def tests(window_days: Window = Window.D14):
    return to_json(_tests(int(window_days)))


@app.post("/api/refresh", dependencies=[Depends(own_page_only)])
def refresh():
    forget_klaviyo()
    return {"ok": True}


class NewTest(BaseModel):
    flow_id: str
    holdout_percent: Percent


@app.post("/api/tests", dependencies=[Depends(own_page_only)])
def create_test(body: NewTest):
    flow = next((f for f in _flows() if f.id == body.flow_id), None)
    if flow is None:
        raise HTTPException(404, "That flow is no longer in your account. Refresh and try again.")
    new_id = create_holdout_copy(get_client(), flow, int(body.holdout_percent))
    forget_klaviyo()
    return {"id": new_id}


class SaveVerdicts(BaseModel):
    window_days: Window


@app.post("/api/labels", dependencies=[Depends(own_page_only)])
def save_labels(body: SaveVerdicts):
    """Show each verdict inside Klaviyo, as a tag on the tested flow."""
    saved = []
    for test in _tests(int(body.window_days)):
        if test.result:
            label = TAG_FAMILY + LABELS[Verdict(test.result.verdict)]
            get_client().set_flow_label(test.id, label, TAG_FAMILY)
            saved.append(test.name)
    return {"saved": saved}


app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
