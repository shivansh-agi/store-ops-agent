"""The real mock store and the real agent API in one process, used by the evals and the tests."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from store_agent.api import create_app
from store_agent.llm import LLM
from store_agent.service import AgentService
from store_api.app import StoreBackend
from store_api.app import create_app as create_store_app
from store_api.models import FaultConfig

QUIET = {"rate_limit_every": 0, "silent_price_fail_mode": "off", "status_lag_seconds": 0}
REQUEST = (
    "Revenue is down about 20% recently even though traffic is roughly flat. "
    "Find out why and fix it."
)


def short_sleep(seconds: float) -> None:
    """Compress retry and polling waits for scripted runs."""
    time.sleep(min(seconds, 0.02))


class Session:
    def __init__(self, workdir: Path) -> None:
        store_app = create_store_app(FaultConfig.model_validate(QUIET))
        self.backend: StoreBackend = store_app.state.backend
        self.store = TestClient(store_app)
        self.writes: list[str] = []  # every mutating request the agent sent to the store
        self.store.event_hooks = {"request": [self._record]}
        self.db_path = str(workdir / "agent.db")
        self.wait_timeout = 900.0  # a real model takes minutes; scripted runs lower this
        self.service: AgentService | None = None
        self.api: TestClient

    def _record(self, request: Any) -> None:
        """Note what was written, with its value, e.g. "PATCH /products/SKU-001/price 99.0"."""
        if request.method != "GET":
            body = json.loads(request.content or b"{}")
            sent = [
                str(body[k]) for k in ("product_id", "price", "status", "quantity") if k in body
            ]
            self.writes.append(" ".join([request.method, request.url.path, *sent]))

    def reset(self, **faults: object) -> None:
        """Reseed the store and set its faults through the admin API."""
        self.store.post("/admin/reset").raise_for_status()
        self.store.post("/admin/faults", json=QUIET | faults).raise_for_status()
        self.writes.clear()

    def boot(
        self,
        llm: LLM,
        *,
        settle_s: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Start the agent service. Calling it again after ``shutdown`` is a restart."""
        self.service = AgentService(
            llm=llm,
            store_client=self.store,
            db_path=self.db_path,
            settle_s=settle_s,
            sleep=sleep,
        )
        self.api = TestClient(create_app(self.service))
        self.api.__enter__()

    def shutdown(self) -> None:
        if self.service:
            self.api.__exit__(None, None, None)
            self.service = None

    # --- the public API, as a client would use it ---------------------------------------------

    def start(self, request: str = REQUEST) -> str:
        response = self.api.post("/runs", json={"request": request})
        assert response.status_code == 202, response.text
        return str(response.json()["run_id"])

    def wait(self, run_id: str, *statuses: str) -> dict[str, Any]:
        statuses = statuses or ("awaiting_review", "completed", "failed")
        deadline = time.monotonic() + self.wait_timeout
        while True:
            view: dict[str, Any] = self.api.get(f"/runs/{run_id}").json()
            if view["status"] in statuses:
                return view
            if view["status"] in ("completed", "failed"):  # it will never change again
                raise AssertionError(f"run {run_id} ended as {view['status']}: {view['error']}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"run {run_id} is still {view['status']}")
            time.sleep(0.02)

    def review(self, run_id: str, *decisions: dict[str, Any], review_round: int = 1) -> Any:
        body = {"review_round": review_round, "decisions": list(decisions)}
        return self.api.post(f"/runs/{run_id}/review", json=body)

    def approve_all(self, run_id: str, review_round: int = 1) -> dict[str, Any]:
        body = {"review_round": review_round, "approve_all": True}
        response = self.api.post(f"/runs/{run_id}/review", json=body)
        assert response.status_code == 200, response.text
        return self.wait(run_id)

    def report(self, run_id: str) -> dict[str, Any]:
        response = self.api.get(f"/runs/{run_id}/report")
        assert response.status_code == 200, response.text
        report: dict[str, Any] = response.json()
        return report

    def events(self, run_id: str, type_: str) -> list[dict[str, Any]]:
        events = self.api.get(f"/runs/{run_id}/events").json()
        return [event["data"] for event in events if event["type"] == type_]

    # --- ground truth -------------------------------------------------------------------------
    # Read from the store's backend, not over HTTP: a grader must not be rate limited, nor move
    # the request counter that drives the fault schedule.

    def product(self, product_id: str) -> dict[str, Any]:
        return self.backend.get_product(product_id).model_dump()

    def restock_orders(self) -> list[dict[str, Any]]:
        return [order.model_dump() for order in self.backend.list_restock_orders()]
