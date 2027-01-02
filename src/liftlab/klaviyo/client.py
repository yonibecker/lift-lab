"""Small Klaviyo API client with guard rails.

It can read data, record synthetic events and create DRAFT flows. It deliberately has no way to turn
a flow on or send a message.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://a.klaviyo.com/api"
REVISION = "2026-10-15"
SYNTHETIC_PREFIX = "liftlab-synthetic-"


class KlaviyoError(RuntimeError):
    pass


def load_key(env_file: Path = Path(".env")) -> str:
    key = os.environ.get("KLAVIYO_API_KEY", "")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "KLAVIYO_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise KlaviyoError("Set KLAVIYO_API_KEY in your environment or in a .env file")
    return key


class Klaviyo:
    def __init__(self, key: str, *, transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        self._sleep = sleep
        self._http = httpx.Client(
            timeout=30,
            transport=transport,
            headers={
                "Authorization": f"Klaviyo-API-Key {key}",
                "revision": REVISION,
                "accept": "application/vnd.api+json",
            },
        )

    def _request(self, method: str, url: str, **kwargs) -> dict[str, Any]:
        if not url.startswith("https://"):
            url = f"{BASE_URL}/{url}"
        if not url.startswith(BASE_URL + "/"):
            raise KlaviyoError("refusing to send the API key to another host")
        for attempt in range(5):
            try:
                response = self._http.request(method, url, **kwargs)
            except httpx.TransportError as error:
                # A write may have gone through, so only reads are safe to repeat.
                if method != "GET" or attempt == 4:
                    raise KlaviyoError(f"{method} failed: {error}") from error
                self._sleep(2**attempt)
                continue
            rate_limited = response.status_code == 429
            server_error = response.status_code >= 500 and method == "GET"
            if (rate_limited or server_error) and attempt < 4:
                self._sleep(float(response.headers.get("Retry-After", 2**attempt)))
                continue
            break
        if response.is_error:
            raise KlaviyoError(f"{method} HTTP {response.status_code}: {_reason(response)}")
        return response.json() if response.content else {}

    def pages(self, path: str, params: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        """Yield every item from a paginated endpoint."""
        body = self._request("GET", path, params=params)
        while True:
            yield from body["data"]
            following = (body.get("links") or {}).get("next")
            if not following:
                return
            body = self._request("GET", following)

    def metric_ids(self) -> dict[str, str]:
        """Metric name -> ID. Names shared by several integrations are left out as ambiguous."""
        found: dict[str, list[str]] = {}
        for metric in self.pages("metrics", {"fields[metric]": "name"}):
            found.setdefault(metric["attributes"]["name"], []).append(metric["id"])
        return {name: ids[0] for name, ids in found.items() if len(ids) == 1}

    def attributed_sales(
        self, flow_ids: list[str], order_metric_id: str, since: str, until: str
    ) -> dict[str, float]:
        """Klaviyo's own attributed revenue per flow. Flows that sent nothing are left out."""
        attributes = {
            "statistics": ["conversion_value", "recipients"],
            "timeframe": {"start": since, "end": until},
            "conversion_metric_id": order_metric_id,
            "filter": f"contains-any(flow_id,{json.dumps(flow_ids)})",
        }
        body = {"data": {"type": "flow-values-report", "attributes": attributes}}
        results = self._request("POST", "flow-values-reports", json=body)
        sales: dict[str, float] = {}
        for row in results["data"]["attributes"]["results"]:
            if row["statistics"].get("recipients"):
                flow_id = row["groupings"]["flow_id"]
                value = row["statistics"].get("conversion_value") or 0.0
                sales[flow_id] = sales.get(flow_id, 0.0) + value
        return sales

    def set_flow_label(self, flow_id: str, label: str, family: str) -> None:
        """Tag a flow with `label`, removing any other tag whose name starts with `family`."""
        params = {"fields[tag]": "name", "filter": f'starts-with(name,"{family}")'}
        tags = {t["attributes"]["name"]: t["id"] for t in self.pages("tags", params)}
        if label not in tags:
            body = {"data": {"type": "tag", "attributes": {"name": label}}}
            tags[label] = self._request("POST", "tags", json=body)["data"]["id"]
        current = {t["id"] for t in self.pages(f"flows/{flow_id}/relationships/tags")}
        link = {"data": [{"type": "flow", "id": flow_id}]}
        if tags[label] not in current:
            self._request("POST", f"tags/{tags[label]}/relationships/flows", json=link)
        for name, tag_id in tags.items():
            if name != label and tag_id in current:
                self._request("DELETE", f"tags/{tag_id}/relationships/flows", json=link)

    def flows(self) -> list[dict[str, Any]]:
        params = {"fields[flow]": "name,status,created", "filter": "equals(archived,false)"}
        return [{"id": f["id"], **f["attributes"]} for f in self.pages("flows", params)]

    def flow_definition(self, flow_id: str) -> dict[str, Any]:
        params = {"additional-fields[flow]": "definition"}
        return self._request("GET", f"flows/{flow_id}", params=params)["data"]["attributes"][
            "definition"
        ]

    def create_draft_flow(self, name: str, definition: dict[str, Any]) -> str:
        for action in definition["actions"]:
            status = (action.get("data") or {}).get("status", "draft")
            if status != "draft":
                raise KlaviyoError(f"refusing to create a flow with a {status!r} step")
        body = {
            "data": {"type": "flow", "attributes": {"name": name, "definition": definition}}
        }
        return self._request("POST", "flows", json=body)["data"]["id"]

    def record_events(self, shoppers: list[dict[str, Any]], *, backfill: bool) -> None:
        """Record events for synthetic shoppers.

        shoppers: [{"external_id", "properties", "events"}]; each event is
        {"metric", "time", "value", "unique_id"}.
        With backfill=True the events never trigger a flow. Shoppers have no email or phone, so they
        can never be messaged. (Klaviyo also silently discards @example.com addresses.)
        """
        batch: list[dict[str, Any]] = []
        size = 0
        for shopper in shoppers:
            if not shopper["external_id"].startswith(SYNTHETIC_PREFIX):
                raise KlaviyoError(f"only synthetic {SYNTHETIC_PREFIX} shoppers are allowed")
        for shopper in shoppers:
            if size + len(shopper["events"]) > 1000:
                self._send_events(batch)
                batch, size = [], 0
            batch.append(_event_entry(shopper, backfill))
            size += len(shopper["events"])
        if batch:
            self._send_events(batch)

    def _send_events(self, batch: list[dict[str, Any]]) -> None:
        body = {
            "data": {
                "type": "event-bulk-create-job",
                "attributes": {"events-bulk-create": {"data": batch}},
            }
        }
        self._request("POST", "event-bulk-create-jobs", json=body)


def _event_entry(shopper: dict[str, Any], backfill: bool) -> dict[str, Any]:
    events = [
        {
            "type": "event",
            "attributes": {
                "properties": {"synthetic": True},
                "metric": {"data": {"type": "metric", "attributes": {"name": e["metric"]}}},
                "time": e["time"],
                "unique_id": e["unique_id"],
                "backfill": backfill,
                **({"value": e["value"], "value_currency": "USD"} if e.get("value") else {}),
            },
        }
        for e in shopper["events"]
    ]
    profile = {"external_id": shopper["external_id"], "properties": shopper.get("properties", {})}
    return {
        "type": "event-bulk-create",
        "attributes": {
            "backfill": backfill,
            "profile": {"data": {"type": "profile", "attributes": profile}},
            "events": {"data": events},
        },
    }


def _reason(response: httpx.Response) -> str:
    try:
        return "; ".join(
            f"{e.get('detail') or e.get('title')} {(e.get('source') or {}).get('pointer', '')}"
            for e in response.json()["errors"]
        )
    except (ValueError, KeyError, TypeError):
        return response.text[:200]
