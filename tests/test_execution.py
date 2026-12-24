"""Read-back verification under the store's injected faults."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from evals.scripts import done, look, price, restock, status
from store_agent.models import ProposalState, RunStatus

SCRIPT = (look("SKU-001"), [price("SKU-001", 99.0)], done())


def run_and_approve(h, *script):
    h.run_script(*(script or SCRIPT))
    run_id = h.start()
    h.wait(run_id)
    h.approve_all(run_id)
    return run_id, h.report(run_id)


def test_silently_dropped_price_is_retried_until_verified(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="first_write")

    run_id, report = run_and_approve(h)

    [change] = report["changes"]
    assert (change["state"], change["attempts"], change["observed"]) == ("verified", 2, 99.0)
    assert h.writes == ["PATCH /products/SKU-001/price 99.0"] * 2
    assert [e["matches"] for e in h.events(run_id, "read_back")] == [False, True]


def test_price_that_never_applies_is_never_called_a_success(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="always")

    _, report = run_and_approve(h)

    assert report["outcome"] == "failed"
    [change] = report["changes"]
    assert (change["state"], change["observed"]) == ("failed", 139.0)
    assert len(h.writes) == 3  # one write and two retries, then give up
    assert "NOT applied: price SKU-001" in report["headline"]
    assert h.product("SKU-001")["price"] == 139.0


def test_one_failure_does_not_hide_or_stop_the_other_changes(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="always")
    script = (look("SKU-001"), [price("SKU-001", 99.0), status("SKU-014", "active")], done())

    _, report = run_and_approve(h, *script)

    states = {c["product_id"]: c["state"] for c in report["changes"]}
    assert states == {"SKU-001": "failed", "SKU-014": "verified"}
    assert report["outcome"] == "partial"
    assert report["headline"].startswith("1 of 2 attempted changes")


def test_status_is_polled_until_the_catalog_catches_up(make_harness) -> None:
    h = make_harness(status_lag_seconds=0.3)
    script = (look("SKU-014"), [status("SKU-014", "active")], done())

    run_id, report = run_and_approve(h, *script)

    assert report["outcome"] == "success"
    assert h.writes == ["PATCH /products/SKU-014/status active"]  # polled, not re-sent
    assert len(h.events(run_id, "read_back")) > 1


def test_status_still_lagging_at_the_deadline_is_unverified(make_harness) -> None:
    h = make_harness(status_lag_seconds=30)
    h.run_script(look("SKU-014"), [status("SKU-014", "active")], done(), settle_s=0.2)
    run_id = h.start()
    h.wait(run_id)
    h.approve_all(run_id)

    report = h.report(run_id)

    assert report["outcome"] == "failed"
    assert report["changes"][0]["state"] == "unverified"
    assert h.writes == ["PATCH /products/SKU-014/status active"]  # slow is not a reason to resend


def test_rate_limits_are_retried(make_harness) -> None:
    h = make_harness(rate_limit_every=3)

    run_id, report = run_and_approve(h)

    assert report["outcome"] == "success"
    assert h.events(run_id, "http_retry"), "the fault never fired, so nothing was tested"


def test_restock_is_verified_by_finding_the_order(make_harness) -> None:
    h = make_harness()
    script = (look("SKU-008"), [restock("SKU-008", 178)], done())

    run_id, report = run_and_approve(h, *script)

    assert report["outcome"] == "success"
    orders = h.store.get(
        "/restock-orders", params={"product_id": "SKU-008", "status": "open"}
    ).json()
    assert [(o["quantity"], o["reason"].endswith(f"[{run_id}:P1]")) for o in orders] == [
        (178, True)
    ]


def test_change_made_behind_our_back_is_not_overwritten(make_harness) -> None:
    h = make_harness()
    h.run_script(*SCRIPT)
    run_id = h.start()
    h.wait(run_id)
    h.store.patch("/products/SKU-001/price", json={"price": 120, "reason": "someone else"})

    response = h.review(run_id, {"proposal_id": "P1", "action": "approve"})

    assert response.status_code == 422 and "changed since" in response.text
    assert h.product("SKU-001")["price"] == 120


def interrupted(h, attempts: int) -> str:
    """Leave a run as it would be if the process died during execution."""
    h.run_script(*SCRIPT)
    run_id = h.start()
    h.wait(run_id)
    run = h.service.get(run_id)
    run.status = RunStatus.EXECUTING
    run.proposals[0].state = ProposalState.APPROVED
    run.proposals[0].attempts = attempts
    h.service.db.save(run)
    h.shutdown()
    return run_id


def test_restart_during_execution_reads_back_and_never_resends(make_harness) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=1)
    h.store.patch("/products/SKU-001/price", json={"price": 99, "reason": "the lost write"})
    h.writes.clear()

    h.run_script()
    report = h.report(run_id)

    assert report["changes"][0]["state"] == "verified" and h.writes == []


def test_restart_before_sending_reports_not_applied(make_harness) -> None:
    h = make_harness()
    run_id = interrupted(h, attempts=0)

    h.run_script()
    report = h.report(run_id)

    assert report["outcome"] == "failed" and h.writes == []
    assert "before anything was sent" in report["changes"][0]["detail"]


# --- only what was approved is written, and only if it is still safe ------------------------------

BOTH = [price("SKU-001", 99.0), status("SKU-014", "active")]


def paused(h, *script) -> str:
    h.run_script(*script)
    run_id: str = h.start()
    h.wait(run_id)
    return run_id


def approve(proposal_id: str) -> dict[str, str]:
    return {"proposal_id": proposal_id, "action": "approve"}


def approve_one_then_the_other(h, run_id: str, break_in_between) -> dict[str, dict]:
    """P1 is approved while all is well; the store changes before P2's approval starts execution."""
    assert h.review(run_id, approve("P1")).status_code == 200
    break_in_between()
    h.writes.clear()
    assert h.review(run_id, approve("P2")).status_code == 200
    h.wait(run_id, "completed")
    return {c["id"]: c for c in h.report(run_id)["changes"]}


def reads_fail_for(h, monkeypatch, product_id: str) -> None:
    get_product = h.backend.get_product

    def flaky(requested: str):
        if requested == product_id:
            raise HTTPException(503, "down")
        return get_product(requested)

    monkeypatch.setattr(h.backend, "get_product", flaky)


def test_superseded_proposals_are_never_written(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 105.0), price("SKU-001", 99.0)]

    _, report = run_and_approve(h, look("SKU-001"), changes, done())

    assert h.writes == ["PATCH /products/SKU-001/price 99.0"]
    assert report["outcome"] == "success"


def test_a_failed_write_is_not_resent_in_a_later_round(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="always")
    run_id = paused(h, look("SKU-001"), BOTH, done(), [status("SKU-014", "active")], done())
    rejection = {"proposal_id": "P2", "action": "reject", "comment": "Once more."}
    h.review(run_id, approve("P1"), rejection)
    h.wait(run_id, "awaiting_review")
    h.writes.clear()

    h.approve_all(run_id, review_round=2)

    assert h.writes == ["PATCH /products/SKU-014/status active"]


def test_a_discount_is_dropped_if_the_stock_ran_out_after_approval(make_harness) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), BOTH, done())

    def sell_out() -> None:
        item = h.backend.products["SKU-001"]
        h.backend.products["SKU-001"] = item.model_copy(update={"stock": 0})

    changes = approve_one_then_the_other(h, run_id, sell_out)

    assert changes["P1"]["state"] == "failed" and "out of stock" in changes["P1"]["detail"]
    assert h.writes == ["PATCH /products/SKU-014/status active"]


@pytest.mark.parametrize(
    "first", [price("SKU-001", 99.0), restock("SKU-008", 100)], ids=["price", "restock"]
)
def test_nothing_is_written_if_the_product_cannot_be_re_read(
    make_harness, monkeypatch, first
) -> None:
    h = make_harness()
    product_id = first[1]["product_id"]
    run_id = paused(h, look(product_id), [first, status("SKU-014", "active")], done())

    changes = approve_one_then_the_other(
        h, run_id, lambda: reads_fail_for(h, monkeypatch, product_id)
    )

    assert changes["P1"]["state"] == "failed"
    assert h.writes == ["PATCH /products/SKU-014/status active"]


def test_sales_between_proposal_and_approval_do_not_block_a_restock(make_harness) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-008"), [restock("SKU-008", 100)], done())
    item = h.backend.products["SKU-008"]
    h.backend.products["SKU-008"] = item.model_copy(update={"stock": item.stock - 30})

    h.approve_all(run_id)

    assert h.report(run_id)["changes"][0]["state"] == "verified"


def test_a_price_one_cent_off_is_not_verified(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = paused(h, *SCRIPT)
    update = h.backend.update_price

    def one_cent_off(product_id: str, body):
        return update(product_id, body.model_copy(update={"price": 99.01}))

    monkeypatch.setattr(h.backend, "update_price", one_cent_off)

    h.approve_all(run_id)

    assert h.report(run_id)["changes"][0]["state"] == "failed"


def test_a_value_already_in_the_store_is_not_written_again(make_harness) -> None:
    h = make_harness()
    run_id = paused(h, look("SKU-001"), BOTH, done())
    by_hand = {"price": 99, "reason": "someone fixed it first"}

    changes = approve_one_then_the_other(
        h, run_id, lambda: h.store.patch("/products/SKU-001/price", json=by_hand)
    )

    assert changes["P1"]["state"] == "verified" and "already showed" in changes["P1"]["detail"]
    assert h.writes == ["PATCH /products/SKU-014/status active"]
