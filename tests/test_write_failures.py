"""Write failures, crash recovery and concurrency, forced on the real mock store."""

from __future__ import annotations

import gc
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from fastapi import HTTPException

from evals.scripts import done, look, price, restock, status
from store_agent import executor
from store_agent.models import ProposalState, RunStatus
from store_agent.persistence import RunStore
from store_agent.service import AgentService
from store_agent.store import StoreError, StoreReader, StoreWriter
from store_api.models import RestockOrder

PRICE_SCRIPT = (look("SKU-001"), [price("SKU-001", 99.0)], done())
RESTOCK_SCRIPT = (look("SKU-008"), [restock("SKU-008", 100)], done())
BOTH = [price("SKU-001", 99.0), status("SKU-014", "active")]


class Crash(BaseException):
    """Stands for the process dying: nothing in the service is allowed to catch it."""


def raising(error: BaseException) -> Callable[..., Any]:
    def fail(*_: Any, **__: Any) -> Any:
        raise error

    return fail


def then_raise(call: Callable[..., Any], error: BaseException) -> Callable[..., Any]:
    """The store does the work, and the caller never hears that it did."""

    def apply_and_fail(*args: Any) -> Any:
        call(*args)
        raise error

    return apply_and_fail


def paused(h: Any, *script: Any) -> str:
    h.run_script(*(script or PRICE_SCRIPT))
    run_id: str = h.start()
    h.wait(run_id)
    return run_id


def applied(h: Any, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    h.approve_all(run_id)
    report = h.report(run_id)
    return report, report["changes"][0]


def open_orders(h: Any, product_id: str = "SKU-008") -> list[dict[str, Any]]:
    return [
        o for o in h.restock_orders() if o["product_id"] == product_id and o["status"] == "open"
    ]


# --- the write or the read-back fails ------------------------------------------------------------


def test_write_the_store_rejects_is_failed_and_not_retried(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    monkeypatch.setattr(h.backend, "update_price", raising(HTTPException(422, "nope")))

    report, change = applied(h, run_id)

    assert (report["outcome"], change["state"]) == ("failed", "failed")
    assert "rejected the write" in change["detail"]
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def test_unreadable_read_back_is_unknown_not_success(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    update = h.backend.update_price

    def update_then_go_dark(*args: Any) -> Any:
        result = update(*args)
        monkeypatch.setattr(h.backend, "get_product", raising(HTTPException(503, "down")))
        return result

    monkeypatch.setattr(h.backend, "update_price", update_then_go_dark)

    report, change = applied(h, run_id)

    assert change["state"] == "unverified" and report["outcome"] != "success"
    assert "Outcome unknown, check the store: price SKU-001." in report["headline"]
    assert "NOT applied" not in report["headline"]


def test_error_after_commit_is_settled_by_reading_not_resending(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    lost = HTTPException(503, "gateway")
    monkeypatch.setattr(h.backend, "update_price", then_raise(h.backend.update_price, lost))

    report, change = applied(h, run_id)

    assert (change["state"], report["outcome"]) == ("verified", "success")
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def test_error_with_nothing_applied_is_unverified_and_not_resent(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    monkeypatch.setattr(h.backend, "update_price", raising(HTTPException(500, "boom")))

    _, change = applied(h, run_id)

    assert change["state"] == "unverified"
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def test_a_brief_outage_while_polling_does_not_end_the_check(make_harness, monkeypatch) -> None:
    h = make_harness(status_lag_seconds=0.3)
    run_id = paused(h, look("SKU-014"), [status("SKU-014", "active")], done())
    get_product, failures = h.backend.get_product, []

    def down_for_the_first_read_back(product_id: str) -> Any:
        if h.writes and len(failures) < 5:  # the first read after the write, and all its retries
            failures.append(1)
            raise HTTPException(503, "down")
        return get_product(product_id)

    monkeypatch.setattr(h.backend, "get_product", down_for_the_first_read_back)

    _, change = applied(h, run_id)

    assert len(failures) == 5 and change["state"] == "verified"


def test_timed_out_restock_is_not_ordered_twice(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *RESTOCK_SCRIPT)
    lost = httpx2.ReadTimeout("timed out")
    create = then_raise(h.backend.create_restock_order, lost)
    monkeypatch.setattr(h.backend, "create_restock_order", create)

    _, change = applied(h, run_id)

    assert change["state"] == "verified"
    assert h.writes == ["POST /restock-orders SKU-008 100"]
    assert [o["quantity"] for o in open_orders(h)] == [100]


def test_order_accepted_but_not_stored_is_failed(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *RESTOCK_SCRIPT)
    ghost = RestockOrder(
        id="RO-999",
        product_id="SKU-008",
        quantity=100,
        unit_cost=28.0,
        total_cost=2800.0,
        status="open",
        created_at="2026-12-01T00:00:00Z",
        reason="",
    )
    monkeypatch.setattr(h.backend, "create_restock_order", lambda _body: ghost)

    report, change = applied(h, run_id)

    assert (report["outcome"], change["state"]) == ("failed", "failed")
    assert "never showed it" in change["detail"]


def test_someone_elses_order_does_not_count_as_ours(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *RESTOCK_SCRIPT)
    create = h.backend.create_restock_order
    monkeypatch.setattr(
        h.backend,
        "create_restock_order",
        lambda body: create(body.model_copy(update={"reason": "placed by someone else"})),
    )

    _, change = applied(h, run_id)

    assert change["state"] == "failed"


def test_a_value_nobody_asked_for_stops_the_retries(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    update = h.backend.update_price
    monkeypatch.setattr(
        h.backend,
        "update_price",
        lambda pid, body: update(pid, body.model_copy(update={"price": 101.0})),
    )

    _, change = applied(h, run_id)

    assert change["state"] == "failed" and "nobody asked for" in change["detail"]
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


@pytest.mark.parametrize(
    ("script", "method", "write"),
    [
        (PRICE_SCRIPT, "update_price", "PATCH /products/SKU-001/price 99.0"),
        (RESTOCK_SCRIPT, "create_restock_order", "POST /restock-orders SKU-008 100"),
    ],
)
def test_a_rate_limited_write_is_retried(make_harness, monkeypatch, script, method, write) -> None:
    h = make_harness()
    run_id = paused(h, *script)
    original = getattr(h.backend, method)
    calls: list[int] = []

    def limited_once(*args: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise HTTPException(429, "slow down", headers={"Retry-After": "1"})
        return original(*args)

    monkeypatch.setattr(h.backend, method, limited_once)

    _, change = applied(h, run_id)

    assert change["state"] == "verified"
    assert h.writes == [write, write]


def test_a_change_of_a_few_cents_is_really_written(make_harness) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), [price("SKU-001", 138.5)], done())

    _, change = applied(h, run_id)

    assert (change["state"], h.product("SKU-001")["price"]) == ("verified", 138.5)
    assert h.writes == ["PATCH /products/SKU-001/price 138.5"]


# --- the store moved between approval and execution ----------------------------------------------


def test_price_that_moved_after_approval_is_not_overwritten(make_harness) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), BOTH, done())
    assert h.review(run_id, {"proposal_id": "P1", "action": "approve"}).status_code == 200
    # Within 30% of 99, so only the "changed since review" check can stop this one.
    h.store.patch("/products/SKU-001/price", json={"price": 120, "reason": "someone else"})
    h.writes.clear()

    assert h.review(run_id, {"proposal_id": "P2", "action": "approve"}).status_code == 200
    h.wait(run_id, "completed")

    changes = {c["id"]: c for c in h.report(run_id)["changes"]}
    assert changes["P1"]["state"] == "failed" and "changed since" in changes["P1"]["detail"]
    assert h.writes == ["PATCH /products/SKU-014/status active"]
    assert h.product("SKU-001")["price"] == 120


def test_order_placed_after_approval_blocks_a_second_one(make_harness) -> None:
    h = make_harness()
    both = (look("SKU-008"), [restock("SKU-008", 100), status("SKU-014", "active")], done())
    h.run_script(*RESTOCK_SCRIPT, *both)
    first = h.start()
    h.wait(first)
    second = h.start()
    h.wait(second)
    assert h.review(second, {"proposal_id": "P1", "action": "approve"}).status_code == 200

    h.approve_all(first)
    assert h.review(second, {"proposal_id": "P2", "action": "approve"}).status_code == 200
    h.wait(second, "completed")

    changes = {c["id"]: c for c in h.report(second)["changes"]}
    assert changes["P1"]["state"] == "failed"
    assert "open restock order" in changes["P1"]["detail"]
    assert len(open_orders(h)) == 1
    decisions = [e for e in h.events(second, "policy_decision") if e["tool"] == "execute"]
    assert [(e["decision"], e["rules"]) for e in decisions] == [
        ("block", ["open_order_exists"]),
        ("allow", []),
    ]


def test_two_runs_approved_at_once_place_one_order(make_harness, monkeypatch) -> None:
    h = make_harness()
    h.run_script(*RESTOCK_SCRIPT, *RESTOCK_SCRIPT)
    first = h.start()
    h.wait(first)
    second = h.start()
    h.wait(second)
    create = h.backend.create_restock_order

    def slow(body: Any) -> Any:
        time.sleep(0.3)
        return create(body)

    monkeypatch.setattr(h.backend, "create_restock_order", slow)
    body = {"review_round": 1, "approve_all": True}

    codes = [h.api.post(f"/runs/{run}/review", json=body).status_code for run in (first, second)]
    reports = [h.wait(run, "completed") and h.report(run) for run in (first, second)]

    assert codes == [200, 200]
    assert sorted(r["outcome"] for r in reports) == ["failed", "success"]
    assert len(open_orders(h)) == 1


# --- unexpected errors and crashes ---------------------------------------------------------------


def test_a_bug_in_one_change_does_not_stop_the_others(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), BOTH, done())
    facts = executor.gather_facts

    def broken_for_one(store: Any, kind: Any, product_id: str, prices: Any) -> Any:
        if product_id == "SKU-001":
            raise TypeError("surprise")
        return facts(store, kind, product_id, prices)

    monkeypatch.setattr(executor, "gather_facts", broken_for_one)

    h.approve_all(run_id)

    states = {c["product_id"]: c["state"] for c in h.report(run_id)["changes"]}
    assert states == {"SKU-001": "failed", "SKU-014": "verified"}


def test_a_bug_right_after_a_write_still_reports_the_store(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    bug = RuntimeError("surprise")
    monkeypatch.setattr(h.backend, "update_price", then_raise(h.backend.update_price, bug))

    _, change = applied(h, run_id)

    assert change["state"] == "verified" and "unexpected RuntimeError" in change["detail"]
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def test_crash_after_writing_is_confirmed_after_restart(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    with monkeypatch.context() as patch:
        patch.setattr(h.backend, "update_price", then_raise(h.backend.update_price, Crash()))
        h.api.post(f"/runs/{run_id}/review", json={"review_round": 1, "approve_all": True})
        h.shutdown()

    h.run_script()
    report = h.report(run_id)

    assert report["changes"][0]["state"] == "verified"
    assert "after execution was interrupted" in report["changes"][0]["detail"]
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def interrupted(h: Any, attempts: int) -> str:
    """Leave a run as it would be if the process died during execution."""
    run_id = paused(h)
    run = h.service.get(run_id)
    run.status = RunStatus.EXECUTING
    run.proposals[0].state = ProposalState.APPROVED
    run.proposals[0].attempts = attempts
    h.service.db.save(run)
    h.shutdown()
    h.writes.clear()
    return run_id


def test_interrupted_write_that_never_landed_is_not_resent(make_harness) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=1)

    h.run_script()

    assert h.report(run_id)["changes"][0]["state"] == "unverified"
    assert h.writes == []


def test_unreadable_store_during_recovery_is_unverified(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=1)
    monkeypatch.setattr(h.backend, "get_product", raising(HTTPException(503, "down")))

    h.run_script()
    change = h.report(run_id)["changes"][0]

    assert change["state"] == "unverified" and "could not be read" in change["detail"]


def test_crash_during_a_revision_is_not_a_finished_run(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), BOTH, done(), Crash())
    run_id = h.start()
    h.wait(run_id)
    decisions = (
        {"proposal_id": "P1", "action": "approve"},
        {"proposal_id": "P2", "action": "reject", "comment": "Leave it."},
    )
    assert h.review(run_id, *decisions).status_code == 200
    h.wait(run_id, "running")
    h.shutdown()

    h.run_script()
    report = h.report(run_id)

    assert (report["status"], report["outcome"]) == ("failed", "partial")
    assert "did not finish" in report["headline"]


def test_a_second_service_on_the_same_database_refuses_to_start(make_harness) -> None:
    h = make_harness()
    h.run_script()

    with pytest.raises(RuntimeError, match="already using"):
        AgentService(llm=h.llm, store_client=h.store, db_path=h.db_path)


def test_a_restock_that_cannot_be_read_back_is_posted_once(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *RESTOCK_SCRIPT)
    listing = h.backend.list_restock_orders
    seeded_only = lambda *a, **k: [o for o in listing(*a, **k) if o.id in ("RO-001", "RO-002")]
    monkeypatch.setattr(h.backend, "list_restock_orders", seeded_only)

    applied(h, run_id)

    assert h.writes == ["POST /restock-orders SKU-008 100"]


def test_a_timed_out_order_that_cannot_be_seen_is_unknown(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *RESTOCK_SCRIPT)
    monkeypatch.setattr(h.backend, "create_restock_order", raising(httpx2.ReadTimeout("t")))

    report, change = applied(h, run_id)

    assert change["state"] == "unverified"
    assert "Outcome unknown" in report["headline"] and "NOT applied" not in report["headline"]


def test_a_crash_right_after_a_write_is_settled_by_reading(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    save, saves = h.service.db.save, []

    def disk_full_once(run: Any) -> None:
        saves.append(1)
        if len(saves) == 3:  # the save right after the write
            raise OSError("disk full")
        save(run)

    monkeypatch.setattr(h.service.db, "save", disk_full_once)

    _, change = applied(h, run_id)

    assert change["state"] == "verified"


def test_a_failing_recovery_check_leaves_the_outcome_unknown(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=1)
    monkeypatch.setattr(executor.Executor, "reconcile", raising(TypeError("surprise")))

    h.run_script()

    assert h.report(run_id)["changes"][0]["state"] == "unverified"


def test_recovery_says_what_happened_and_closes_the_trace(make_harness) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=1)

    h.run_script()

    assert h.report(run_id)["error"] == "the service restarted during execution"
    assert h.events(run_id, "run_finished")


def test_a_crash_mid_investigation_keeps_queued_proposals(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], Crash())
    run_id = h.start()
    h.shutdown()  # waits for the job, which dies on the third model call

    h.run_script()
    view = h.wait(run_id)

    assert view["status"] == "awaiting_review"
    assert [c["value"] for c in view["pending_changes"]] == [99.0]


# --- one process per database --------------------------------------------------------------------


def test_the_lock_outlives_garbage_collection(make_harness) -> None:
    h = make_harness()
    h.run_script()
    gc.collect()

    with pytest.raises(RuntimeError, match="already using"):
        AgentService(llm=h.llm, store_client=h.store, db_path=h.db_path)


def test_another_process_cannot_take_the_same_database(tmp_path) -> None:
    path = str(tmp_path / "agent.db")
    mine = RunStore(path)
    code = "import sys; from store_agent.persistence import RunStore; RunStore(sys.argv[1])"

    other = subprocess.run(
        [sys.executable, "-c", code, path],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    mine.close()

    assert other.returncode != 0 and "already using" in other.stderr


# --- the review API ------------------------------------------------------------------------------


def test_approve_all_with_explicit_decisions_is_refused(make_harness) -> None:
    h = make_harness()
    run_id = paused(h)
    reject = {"proposal_id": "P1", "action": "reject", "comment": "No."}
    body = {"review_round": 1, "approve_all": True, "decisions": [reject]}

    assert h.api.post(f"/runs/{run_id}/review", json=body).status_code == 422
    assert h.writes == []


def test_a_double_submitted_review_is_recorded_once(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    validate = h.service._validate
    barrier = threading.Barrier(2, timeout=5)

    def validate_together(*args: Any) -> Any:
        checked = validate(*args)
        barrier.wait()  # both requests pass validation before either records
        return checked

    monkeypatch.setattr(h.service, "_validate", validate_together)
    codes: list[int] = []
    body = {"review_round": 1, "approve_all": True}
    threads = [
        threading.Thread(
            target=lambda: codes.append(h.api.post(f"/runs/{run_id}/review", json=body).status_code)
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    h.wait(run_id, "completed")
    assert sorted(codes) == [200, 409]
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]


def test_a_rejection_is_not_overwritten_by_a_concurrent_approval(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), BOTH, done())
    validate = h.service._validate
    barrier = threading.Barrier(2, timeout=5)

    def validate_together(*args: Any) -> Any:
        checked = validate(*args)
        barrier.wait()
        return checked

    monkeypatch.setattr(h.service, "_validate", validate_together)
    codes: list[int] = []
    decisions = (
        {"proposal_id": "P1", "action": "approve"},
        {"proposal_id": "P1", "action": "reject", "comment": "No."},
    )
    threads = [
        threading.Thread(target=lambda d=d: codes.append(h.review(run_id, d).status_code))
        for d in decisions
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(codes) == [200, 409]


def test_report_is_409_while_executing(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h)
    release = threading.Event()
    update = h.backend.update_price

    def wait_then_update(*args: Any) -> Any:
        release.wait(timeout=5)
        return update(*args)

    monkeypatch.setattr(h.backend, "update_price", wait_then_update)
    h.api.post(f"/runs/{run_id}/review", json={"review_round": 1, "approve_all": True})

    assert h.api.get(f"/runs/{run_id}/report").status_code == 409
    assert h.api.get(f"/runs/{run_id}").json()["stage"] == "executing"
    release.set()
    h.wait(run_id, "completed")


# --- the store client ----------------------------------------------------------------------------


def client_answering(*responses: httpx2.Response) -> httpx2.Client:
    queue = list(responses)
    transport = httpx2.MockTransport(lambda _request: queue.pop(0))
    return httpx2.Client(transport=transport, base_url="http://store")


def test_a_huge_retry_after_is_capped() -> None:
    limited = httpx2.Response(429, headers={"Retry-After": "86400"})
    waits: list[float] = []
    reader = StoreReader(
        client_answering(limited, httpx2.Response(200, json=[])), sleep=waits.append
    )

    assert reader.products() == []
    assert waits == [60.0]


def test_rate_limits_get_several_retries_with_growing_waits() -> None:
    replies = [httpx2.Response(429)] * 3 + [httpx2.Response(200, json=[])]
    waits: list[float] = []
    reader = StoreReader(client_answering(*replies), sleep=waits.append)

    assert reader.products() == []
    assert waits == [0.5, 1.0, 2.0]


@pytest.mark.parametrize(
    ("reply", "send"),
    [
        (httpx2.Response(200, text="<html>"), lambda w: w.set_price("SKU-001", 99.0, "x")),
        (
            httpx2.Response(201, json={"ok": True}),
            lambda w: w.create_restock_order("SKU-008", 5, "x"),
        ),
    ],
    ids=["not-json", "not-an-order"],
)
def test_an_unreadable_reply_to_a_write_may_have_been_applied(reply, send) -> None:
    writer = StoreWriter(client_answering(reply))

    with pytest.raises(StoreError) as caught:
        send(writer)

    assert caught.value.maybe_applied


@pytest.mark.parametrize("body", [None, {"detail": "maintenance"}, [{"id": 1}]])
def test_an_unexpected_payload_is_a_store_error(body: object) -> None:
    reader = StoreReader(client_answering(httpx2.Response(200, json=body)))

    with pytest.raises(StoreError):
        reader.products()
