"""What a run may claim: its outcome, its headline and the figures in its prose."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import HTTPException

from evals.scripts import done, look, price, restock, status
from store_agent.models import BlockedCall, Proposal, Run
from store_agent.report import attempted_changes

BOTH = [price("SKU-001", 99.0), status("SKU-014", "active")]


def run_with(*history: str) -> Run:
    """A run whose attempts on one target ended in these states, in order."""
    run = Run(id="r", request="", created_at="")
    for round_, state in enumerate(history, start=1):
        if state == "blocked":
            run.blocked.append(
                BlockedCall(
                    kind="price", product_id="SKU-001", value=1.0, violations=["x"], message=""
                )
            )
            continue
        run.proposals.append(
            Proposal(
                id=f"P{round_}",
                kind="price",
                product_id="SKU-001",
                current=139.0,
                proposed_value=99.0,
                value=99.0,
                reason="",
                evidence=["q1"],
                review_round=round_,
                state=state,
            )
        )
    return run


@pytest.mark.parametrize(
    ("history", "counted"),
    [
        (["verified", "rejected"], ["verified", "rejected"]),
        (["verified", "failed"], ["verified", "failed"]),
        (["failed", "rejected"], ["failed", "rejected"]),
        (["unverified", "rejected"], ["unverified", "rejected"]),
        (["rejected", "verified"], ["verified"]),
        (["failed", "verified"], ["verified"]),
        (["blocked", "verified"], ["verified"]),
        (["rejected", "rejected"], ["rejected"]),
        (["verified", "rejected", "verified"], ["verified"]),
    ],
)
def test_a_later_attempt_never_hides_a_write_or_a_failure(history, counted) -> None:
    assert [state for _, _, state in attempted_changes(run_with(*history))] == counted


def finished(h: Any, run_id: str) -> dict[str, Any]:
    h.approve_all(run_id)
    report: dict[str, Any] = h.report(run_id)
    return report


def started(h: Any, *script: Any) -> str:
    h.run_script(*script)
    run_id: str = h.start()
    h.wait(run_id)
    return run_id


def reject(proposal_id: str) -> dict[str, str]:
    return {"proposal_id": proposal_id, "action": "reject", "comment": "No."}


def approve(proposal_id: str) -> dict[str, str]:
    return {"proposal_id": proposal_id, "action": "approve"}


def test_rejected_follow_up_does_not_erase_an_applied_change(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), BOTH, done(), [price("SKU-001", 105.0)], done(), done())
    assert h.review(run_id, approve("P1"), reject("P2")).status_code == 200
    h.wait(run_id, "awaiting_review")

    assert h.review(run_id, reject("P3"), review_round=2).status_code == 200
    h.wait(run_id, "completed")
    report = h.report(run_id)

    assert report["outcome"] == "partial"
    assert report["headline"].startswith("1 of 3 attempted changes applied and verified.")
    assert "price SKU-001 (follow-up rejected)" in report["headline"]
    assert h.product("SKU-001")["price"] == 99.0


def test_a_refused_follow_up_is_still_reported(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), BOTH, done(), [price("SKU-001", 95.0)], done())

    h.review(run_id, approve("P1"), reject("P2"))  # 95 is 32% below the run's starting price
    h.wait(run_id, "completed")
    report = h.report(run_id)

    assert report["outcome"] == "partial"
    assert "price SKU-001 (follow-up blocked)" in report["headline"]


def test_cut_off_investigation_is_never_a_success(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0)], RuntimeError("model is down"))

    report = finished(h, run_id)

    assert report["changes"][0]["state"] == "verified"
    assert report["outcome"] == "incomplete"
    assert "did not finish" in report["headline"]


def test_change_lost_to_a_store_error_is_still_counted(make_harness, monkeypatch) -> None:
    h = make_harness()
    get_product = h.backend.get_product

    def unreadable_listing(product_id: str) -> Any:
        if product_id == "SKU-014":
            raise HTTPException(429, "slow down", headers={"Retry-After": "1"})
        return get_product(product_id)

    monkeypatch.setattr(h.backend, "get_product", unreadable_listing)
    run_id = started(h, look("SKU-001"), BOTH, done())

    report = finished(h, run_id)

    assert [b["violations"] for b in report["blocked_by_policy"]] == [["store_unreadable"]]
    assert report["outcome"] == "partial"
    assert "NOT applied: status SKU-014 (blocked)" in report["headline"]


def test_malformed_write_is_still_counted(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 99.0), restock("SKU-008", "100")]
    run_id = started(h, look("SKU-001"), changes, done())

    report = finished(h, run_id)

    assert [b["violations"] for b in report["blocked_by_policy"]] == [["invalid_input"]]
    assert report["outcome"] == "partial"


def test_absurd_numbers_are_refused_as_input(make_harness) -> None:
    h = make_harness()
    absurd = [price("SKU-001", 1e308), restock("SKU-008", 10**30)]
    next_run = (look("SKU-001"), [price("SKU-001", 99.0)], done())
    run_id = started(h, look("SKU-001"), absurd, done(), *next_run)
    view = h.wait(run_id)

    assert view["status"] == "completed"
    assert {code for b in view["blocked_by_policy"] for code in b["violations"]} == {
        "invalid_input"
    }
    second = h.start()
    h.wait(second)
    edit = {"proposal_id": "P1", "action": "edit", "value": 1e308}
    assert h.review(second, edit).status_code == 422


def test_review_round_limit_is_said_out_loud(make_harness) -> None:
    h = make_harness()
    revisions = ([price("SKU-001", 100.0)], done(), [price("SKU-001", 101.0)], done())
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0)], done(), *revisions)

    for round_, proposal_id in enumerate(["P1", "P2", "P3"], start=1):
        h.wait(run_id, "awaiting_review")
        assert h.review(run_id, reject(proposal_id), review_round=round_).status_code == 200
    h.wait(run_id, "completed")
    report = h.report(run_id)

    assert report["outcome"] == "rejected"
    assert "limit of 3 review rounds" in report["error"]
    assert h.events(run_id, "review_limit_reached")


def test_price_cannot_be_walked_down_over_review_rounds(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), BOTH, done(), [price("SKU-001", 70.0)], done())

    assert h.review(run_id, approve("P1"), reject("P2")).status_code == 200
    view = h.wait(run_id, "completed")

    [blocked] = view["blocked_by_policy"]
    assert blocked["violations"] == ["run_price_limit"]
    assert h.product("SKU-001")["price"] == 99.0


def finding(product_id: str, explanation: str) -> dict[str, Any]:
    return {
        "product_id": product_id,
        "issue": "other",
        "explanation": explanation,
        "evidence": ["q1"],
    }


def test_figures_typed_about_another_product_are_cut_out(make_harness) -> None:
    h = make_harness()
    wrong = done("Summary.", [finding("SKU-001", "Only 105 units are left.")])
    run_id = started(h, look("SKU-008"), [restock("SKU-008", 100)], wrong, wrong, wrong)

    [published] = h.wait(run_id)["diagnosis"]["findings"]

    assert published["explanation"] == "Only [unverified] units are left."


def test_finding_about_no_real_product_is_dropped(make_harness) -> None:
    h = make_harness()
    wrong = done("Summary.", [finding("Revenue fell 99% (SKU-001)", "Bad.")])
    run_id = started(h, look("SKU-001"), wrong, wrong, wrong)

    h.wait(run_id)
    diagnosis = h.report(run_id)["diagnosis"]

    assert diagnosis["findings"] == []
    assert "99" not in str(diagnosis)


def test_store_wide_finding_is_allowed(make_harness) -> None:
    h = make_harness()
    run_id = started(
        h, look("SKU-001"), done("Summary.", [finding("store", "One price drives it.")])
    )

    [published] = h.wait(run_id)["diagnosis"]["findings"]

    assert published["explanation"] == "One price drives it."


def test_every_cited_query_is_shown_with_the_text(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), done("It now costs {q1.price}."))

    view = h.wait(run_id)
    report = h.report(run_id)

    assert report["diagnosis"]["summary"] == "It now costs 139."
    for evidence in (view["diagnosis"]["evidence"], report["evidence"]):
        assert evidence["q1"]["input"] == {"product_id": "SKU-001"}
        assert evidence["q1"]["rows"][0]["price"] == 139.0


def test_edited_value_is_shown_with_its_own_impact(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-008"), [restock("SKU-008", 50)], done())

    edit = {"proposal_id": "P1", "action": "edit", "value": 178}
    view = h.review(run_id, edit).json()

    [change] = view["decided_changes"]
    assert (change["impact"]["order_total"], change["impact"]["stock_after_delivery"]) == (
        4984.0,
        283,
    )


def test_trace_records_every_decision(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 20.0), price("SKU-001", 99.0)]
    run_id = started(h, look("SKU-001"), changes, done())

    finished(h, run_id)

    decisions = [(e["tool"], e["decision"]) for e in h.events(run_id, "policy_decision")]
    assert decisions == [
        ("get_product", "allow"),
        ("propose_price_change", "block"),
        ("propose_price_change", "ask"),
        ("submit_report", "allow"),
        ("review:approve", "ask"),
        ("execute", "allow"),
    ]
    events = h.api.get(f"/runs/{run_id}/events").json()
    assert {e["type"] for e in events} >= {
        "run_started",
        "llm_call",
        "tool_call",
        "citation_check",
        "awaiting_review",
        "review_received",
        "write_attempt",
        "read_back",
        "write_outcome",
        "run_finished",
    }
    first_call = h.events(run_id, "tool_call")[0]
    assert first_call["input"] == {"product_id": "SKU-001"}
    assert first_call["output"]["ref"] == "q1" and "latency_ms" in first_call
    assert {"usage", "latency_ms", "model"} <= h.events(run_id, "llm_call")[0].keys()


def test_an_unknown_outcome_is_never_counted_as_verified(make_harness, monkeypatch) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), BOTH, done())

    def broken(*_: Any) -> Any:
        raise HTTPException(500, "boom")

    monkeypatch.setattr(h.backend, "update_price", broken)

    report = finished(h, run_id)

    assert report["outcome"] == "partial"
    assert report["headline"].startswith("1 of 2 attempted changes applied and verified.")


def test_success_on_one_field_does_not_hide_a_failure_on_another(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="always")
    changes = [price("SKU-014", 55.0), status("SKU-014", "active")]
    run_id = started(h, look("SKU-014"), changes, done())

    report = finished(h, run_id)

    assert report["outcome"] == "partial"
    assert "NOT applied: price SKU-014 (failed)" in report["headline"]


def test_asking_for_what_is_already_true_is_not_a_failure(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 99.0), status("SKU-002", "active")]
    run_id = started(h, look("SKU-001"), changes, done())

    assert finished(h, run_id)["outcome"] == "success"


def test_a_superseded_proposal_is_not_counted(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 105.0), price("SKU-001", 99.0)]
    run_id = started(h, look("SKU-001"), changes, done(), done())

    h.review(run_id, reject("P2"))
    h.wait(run_id, "completed")

    assert h.report(run_id)["outcome"] == "rejected"


def test_findings_without_a_verified_change_are_listed(make_harness) -> None:
    h = make_harness()
    findings = [finding(pid, "Something.") for pid in ("SKU-001", "SKU-008", "store")]
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0)], done("S.", findings))

    report = finished(h, run_id)

    assert report["diagnosis"]["findings_without_a_verified_change"] == ["SKU-008"]


def test_product_names_with_digits_are_not_figures(make_harness) -> None:
    h = make_harness()
    text = "The GaN 65W Dual-Port Wall Charger sells well."
    run_id = started(h, look("SKU-016"), done(text))

    assert h.wait(run_id)["diagnosis"]["summary"] == text


def test_asking_again_for_an_order_already_placed_is_not_a_failure(make_harness) -> None:
    h = make_harness()
    changes = [restock("SKU-008", 100), status("SKU-014", "active")]
    again = [restock("SKU-008", 100)]  # refused: the order placed a moment ago is open
    run_id = started(h, look("SKU-008"), changes, done(), again, done())

    h.review(run_id, approve("P1"), reject("P2"))
    h.wait(run_id, "completed")

    assert h.report(run_id)["headline"] == (
        "1 of 2 attempted changes applied and verified. NOT applied: status SKU-014 (rejected)."
    )


def test_a_finding_citing_missing_evidence_is_sent_back(make_harness) -> None:
    h = make_harness()
    missing = finding("SKU-001", "It was repriced.") | {"evidence": ["q9"]}
    fixed = missing | {"evidence": ["q1"]}
    run_id = started(h, look("SKU-001"), done("S.", [missing]), done("S.", [fixed]))

    h.wait(run_id)

    assert [e["ok"] for e in h.events(run_id, "citation_check")] == [False, True]


def test_a_refused_return_to_an_earlier_value_is_reported() -> None:
    run = run_with("verified", "verified", "blocked")
    run.proposals[1].value = 109.0  # the price has since moved on from the first verified 99
    run.blocked[0].value, run.blocked[0].after = 99.0, 2

    assert [state for *_, state in attempted_changes(run)] == ["verified", "blocked"]

    run.blocked[0].value = 109.0  # asking for what is in place misses nothing
    assert [state for *_, state in attempted_changes(run)] == ["verified"]
