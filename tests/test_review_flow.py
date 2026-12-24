"""Policy at dispatch, pause before writes, review, persistence and the final report."""

from __future__ import annotations

import pytest

from evals.scripts import done, look, price, restock, status


def test_nothing_is_written_until_a_human_approves(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], done())
    run_id = h.start()

    view = h.wait(run_id)

    assert view["status"] == "awaiting_review"
    [change] = view["pending_changes"]
    assert (change["current"], change["value"]) == (139.0, 99.0)
    assert change["impact"]["change_pct"] == -28.8
    assert change["evidence"][0]["rows"][0]["id"] == "SKU-001"
    assert h.writes == []
    assert h.api.get(f"/runs/{run_id}/report").status_code == 409

    h.approve_all(run_id)

    report = h.report(run_id)
    assert report["outcome"] == "success"
    assert report["changes"][0]["observed"] == 99.0
    assert h.product("SKU-001")["price"] == 99.0


def test_blocked_writes_never_reach_the_review_queue_or_the_store(make_harness) -> None:
    h = make_harness()
    h.run_script(
        look("SKU-019"),  # out of stock
        [
            price("SKU-001", 20.0),  # below unit cost and more than 30%
            price("SKU-002", 1000.0),  # more than 30%
            price("SKU-019", 15.0),  # discounting an out-of-stock product
            restock("SKU-008", 400),  # $11,200
            restock("SKU-019", 10),  # already on order
            status("SKU-001", "active"),  # no change
            price("SKU-999", 5.0),  # no such product
            price("SKU-001", 99.0, ref="q42"),  # made-up evidence
            price("SKU-001", 99.0, reason="Sales fell 80%."),  # unverifiable figure
            ("delete_product", {"product_id": "SKU-001"}),
        ],
        done(),
    )
    run_id = h.start()

    view = h.wait(run_id)

    assert view["status"] == "completed"
    assert view["pending_changes"] == []
    assert h.writes == []
    blocked = {
        (b["product_id"], code) for b in view["blocked_by_policy"] for code in b["violations"]
    }
    assert blocked >= {
        ("SKU-001", "below_unit_cost"),
        ("SKU-001", "price_step_limit"),
        ("SKU-019", "out_of_stock_discount"),
        ("SKU-008", "restock_cost_limit"),
        ("SKU-019", "open_order_exists"),
        ("SKU-999", "unknown_product"),
        ("SKU-001", "unverified_reason"),
    }
    decisions = [e["decision"] for e in h.events(run_id, "policy_decision")]
    assert decisions.count("block") == 10
    assert h.report(run_id)["outcome"] == "blocked"


def test_review_edits_are_revalidated_and_bad_requests_change_nothing(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], done())
    run_id = h.start()
    h.wait(run_id)

    below_cost = {"proposal_id": "P1", "action": "edit", "value": 10.0}
    response = h.review(run_id, below_cost)
    assert response.status_code == 422 and "below unit cost" in response.text

    for decision in (
        {"proposal_id": "P1", "action": "edit", "value": True},
        {"proposal_id": "P1", "action": "edit", "value": "99"},
        {"proposal_id": "P1", "action": "edit"},
        {"proposal_id": "P1", "action": "approve", "value": 101.0},
        {"proposal_id": "P1", "action": "reject"},
        {"proposal_id": "P7", "action": "approve"},
        {"proposal_id": "P1", "action": "approve", "new_price": 105.0},  # misspelled field
    ):
        assert h.review(run_id, decision).status_code == 422, decision
    twice = {"proposal_id": "P1", "action": "approve"}
    assert h.review(run_id, twice, twice).status_code == 422
    assert h.wait(run_id)["status"] == "awaiting_review" and h.writes == []

    assert (
        h.review(run_id, {"proposal_id": "P1", "action": "edit", "value": 105.0}).status_code == 200
    )
    h.wait(run_id, "completed")
    change = h.report(run_id)["changes"][0]
    assert (change["proposed_value"], change["value"], change["observed"]) == (99.0, 105.0, 105.0)


def test_rejection_sends_the_agent_back_and_stale_approvals_are_refused(make_harness) -> None:
    h = make_harness()
    h.run_script(
        look("SKU-001"),
        [price("SKU-001", 99.0)],
        done(),
        [price("SKU-001", 109.0)],  # the revision after the rejection
        done("Proposed a smaller cut."),
    )
    run_id = h.start()
    h.wait(run_id)

    comment = "Too deep a cut, try about 109."
    rejection = {"proposal_id": "P1", "action": "reject", "comment": comment}
    assert h.review(run_id, rejection).status_code == 200
    view = h.wait(run_id, "awaiting_review")

    assert view["review_round"] == 2
    assert [p["id"] for p in view["pending_changes"]] == ["P2"]
    feedback = h.llm.seen[-2][-1]["content"][0]["text"]
    assert comment in feedback

    # A retried approve_all from round one must not approve what appeared in round two.
    stale = h.api.post(f"/runs/{run_id}/review", json={"review_round": 1, "approve_all": True})
    assert stale.status_code == 409 and h.writes == []

    h.approve_all(run_id, review_round=2)
    report = h.report(run_id)
    # The revision replaced the rejected change for the same target, and it is in the store.
    assert report["outcome"] == "success"
    assert [(c["id"], c["state"]) for c in report["changes"]] == [
        ("P1", "rejected"),
        ("P2", "verified"),
    ]
    assert h.product("SKU-001")["price"] == 109.0


def test_partial_decisions_wait_for_the_rest(make_harness) -> None:
    h = make_harness()
    h.run_script(
        look("SKU-001"), [price("SKU-001", 99.0), status("SKU-014", "active")], done(), done()
    )
    run_id = h.start()
    h.wait(run_id)

    assert h.review(run_id, {"proposal_id": "P1", "action": "approve"}).status_code == 200
    view = h.wait(run_id)
    assert view["status"] == "awaiting_review" and h.writes == []
    assert [p["id"] for p in view["pending_changes"]] == ["P2"]
    again = h.review(run_id, {"proposal_id": "P1", "action": "approve"})
    assert again.status_code == 422

    skip = {"proposal_id": "P2", "action": "reject", "comment": "Leave it hidden."}
    assert h.review(run_id, skip).status_code == 200
    h.wait(run_id, "completed")
    report = h.report(run_id)
    assert report["outcome"] == "partial"
    assert "NOT applied: status SKU-014 (rejected)" in report["headline"]
    assert h.product("SKU-014")["status"] == "hidden"


def test_paused_run_survives_a_restart(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], done())
    run_id = h.start()
    before = h.wait(run_id)
    h.shutdown()

    h.run_script()  # a new service process on the same database
    after = h.wait(run_id)

    assert after["status"] == "awaiting_review"
    assert after["pending_changes"] == before["pending_changes"]
    h.approve_all(run_id)
    assert h.report(run_id)["outcome"] == "success"


def test_two_runs_cannot_both_order_the_same_restock(make_harness) -> None:
    h = make_harness()
    script = (look("SKU-008"), [restock("SKU-008", 100)], done())
    h.run_script(*script, *script)
    first = h.start()
    h.wait(first)
    second = h.start()
    h.wait(second)

    h.approve_all(first)
    response = h.api.post(f"/runs/{second}/review", json={"review_round": 1, "approve_all": True})

    assert response.status_code == 422 and "open restock order" in response.text
    assert h.writes == ["POST /restock-orders SKU-008 100"]


def test_model_failure_is_reported_and_queued_changes_stay_reviewable(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], RuntimeError("model is down"))
    run_id = h.start()

    view = h.wait(run_id)

    assert view["status"] == "awaiting_review" and "model is down" in view["error"]


def test_a_run_that_never_reports_has_failed(make_harness) -> None:
    h = make_harness()
    h.run_script("I think it is probably fine.", "Still fine.", "Really.")
    run_id = h.start()

    view = h.wait(run_id)

    assert view["status"] == "failed"
    assert h.report(run_id)["outcome"] == "error"


def test_typed_figures_are_sent_back_then_cut_out(make_harness) -> None:
    h = make_harness()
    wrong = done("Revenue fell 42% because of pricing.")
    h.run_script(look("SKU-001"), wrong, wrong, wrong)
    run_id = h.start()

    h.wait(run_id)

    report = h.report(run_id)
    assert report["diagnosis"]["summary"] == "Revenue fell [unverified]% because of pricing."
    assert report["diagnosis"]["withheld"] == ["'42' was typed directly; cite a tool result cell"]
    assert [e["ok"] for e in h.events(run_id, "citation_check")] == [False, False, False]


def test_unknown_run_is_404(make_harness) -> None:
    h = make_harness()
    h.run_script()
    assert h.api.get("/runs/nope").status_code == 404
    assert h.api.get("/runs/nope/events").status_code == 404


def test_one_invalid_decision_rejects_the_whole_batch(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0), status("SKU-014", "active")], done())
    run_id = h.start()
    h.wait(run_id)

    response = h.review(
        run_id,
        {"proposal_id": "P1", "action": "approve"},
        {"proposal_id": "P2", "action": "reject"},  # no comment
    )

    assert response.status_code == 422
    assert len(h.wait(run_id)["pending_changes"]) == 2


def test_an_edit_is_checked_against_the_run_start_price_too(make_harness) -> None:
    h = make_harness()
    h.run_script(
        look("SKU-001"),
        [price("SKU-001", 99.0), status("SKU-014", "active")],
        done(),
        [price("SKU-001", 105.0)],
        done(),
    )
    run_id = h.start()
    h.wait(run_id)
    h.review(
        run_id,
        {"proposal_id": "P1", "action": "approve"},
        {"proposal_id": "P2", "action": "reject", "comment": "Not yet."},
    )
    h.wait(run_id, "awaiting_review")

    # 29% below the 99 just written, but 50% below the 139 the run started from.
    edit = {"proposal_id": "P3", "action": "edit", "value": 70.0}
    response = h.review(run_id, edit, review_round=2)

    assert response.status_code == 422 and "run started" in response.text


def test_true_is_not_a_quantity(make_harness) -> None:
    h = make_harness()
    h.run_script(look("SKU-008"), [restock("SKU-008", 100)], done())
    run_id = h.start()
    h.wait(run_id)

    edit = {"proposal_id": "P1", "action": "edit", "value": True}

    assert h.review(run_id, edit).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        b'{"review_round": NaN, "approve_all": true}',
        b'{"review_round": 1, "approve_all": true, "\\ud800": 1}',
        b'{"review_round": 1, "decisions": [{"proposal_id": "\\ud800", "action": "approve"}]}',
    ],
)
def test_input_that_cannot_be_stored_or_echoed_is_refused(make_harness, body: bytes) -> None:
    h = make_harness()
    h.run_script(look("SKU-001"), [price("SKU-001", 99.0)], done())
    run_id = h.start()
    h.wait(run_id)
    headers = {"content-type": "application/json"}

    response = h.api.post(f"/runs/{run_id}/review", content=body, headers=headers)

    assert response.status_code == 422
    assert h.wait(run_id)["status"] == "awaiting_review" and h.writes == []
