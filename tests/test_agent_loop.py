"""The agent loop: what it runs, what it refuses, and what the model and reviewer are told."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from evals.harness import short_sleep
from evals.scripted_llm import ScriptedLLM
from evals.scripts import done, look, price, restock, status
from store_agent.api import create_app
from store_agent.service import AgentService
from store_api.seed import build_seed_metrics

BOTH = [price("SKU-001", 99.0), status("SKU-014", "active")]


def started(h: Any, *script: Any) -> str:
    h.run_script(*script)
    run_id: str = h.start()
    h.wait(run_id)
    return run_id


def call(tool: str, **args: Any) -> tuple[str, dict[str, Any]]:
    return (tool, {"reason": "Fix.", "evidence": ["q1"], **args})


# --- what the loop runs --------------------------------------------------------------------------


class CutOff(ScriptedLLM):
    """The turn that proposes is cut off by the token limit."""

    def complete(self, system: str, tools: Any, messages: Any) -> Any:
        turn = super().complete(system, tools, messages)
        if any(c.name.startswith("propose") for c in turn.tool_calls):
            return dataclasses.replace(turn, stop_reason="max_tokens")
        return turn


def test_nothing_from_a_truncated_turn_is_run(make_harness) -> None:
    h = make_harness()
    h.llm = CutOff([look("SKU-001"), [price("SKU-001", 99.0)], done()])
    h.boot(h.llm, sleep=short_sleep)

    view = h.wait(h.start())

    assert view["pending_changes"] == [] and "max_tokens" in view["error"]


def test_the_report_waits_until_proposal_results_were_seen(make_harness) -> None:
    h = make_harness()
    early = [price("SKU-001", 99.0), *done("Early.")]

    run_id = started(h, look("SKU-001"), early, done("Late."))

    assert h.wait(run_id)["diagnosis"]["summary"] == "Late."


def test_running_out_of_steps_is_not_a_clean_finish(make_harness) -> None:
    h = make_harness()
    h.llm = ScriptedLLM([look("SKU-001")] * 3)
    h.service = AgentService(llm=h.llm, store_client=h.store, db_path=h.db_path, max_steps=2)
    h.api = TestClient(create_app(h.service))
    h.api.__enter__()

    run_id = h.start()
    h.wait(run_id)
    report = h.report(run_id)

    assert report["outcome"] == "error" and "step limit" in report["error"]


def test_a_run_that_crashes_is_reported_as_failed(make_harness, monkeypatch) -> None:
    h = make_harness()

    def down() -> Any:
        raise HTTPException(503, "down")

    monkeypatch.setattr(h.backend, "list_products", lambda **_: down())
    h.run_script()
    run_id = h.start()
    h.wait(run_id)
    report = h.report(run_id)

    assert (report["status"], report["outcome"]) == ("failed", "error")
    assert "503" in report["error"] and report["headline"].startswith("The run failed")


# --- malformed input ------------------------------------------------------------------------------


def test_a_number_too_large_to_store_is_refused_and_the_run_stays_readable(make_harness) -> None:
    h = make_harness()
    huge = call("propose_restock_order", product_id="SKU-008", quantity=float("inf"))
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0), huge], done())
    h.shutdown()

    h.run_script()
    view = h.wait(run_id)

    assert view["status"] == "awaiting_review"
    assert [b["violations"] for b in view["blocked_by_policy"]] == [["invalid_input"]]
    assert h.api.get(f"/runs/{run_id}/events").status_code == 200


@pytest.mark.parametrize("product_id", [["SKU-008"], {"id": "SKU-008"}])
def test_a_product_id_that_is_not_text_is_refused(make_harness, product_id) -> None:
    h = make_harness()
    odd = call("propose_restock_order", product_id=product_id, quantity=100)

    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0), odd], done())
    view = h.wait(run_id)

    assert view["status"] == "awaiting_review" and view["error"] is None
    assert [c["product_id"] for c in view["pending_changes"]] == ["SKU-001"]


def test_a_near_miss_product_id_still_counts_the_missed_change(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0), restock("sku-008 ", 100)], done())

    h.approve_all(run_id)
    report = h.report(run_id)

    assert report["outcome"] == "partial"
    assert "restock SKU-008 (blocked)" in report["headline"]


@pytest.mark.parametrize(
    "product_id", ["SKU-001 (AeroPod Pro)", "SKU 001", "aeropod pro wireless earbuds", "sku-001"]
)
def test_a_refused_write_is_filed_under_the_product_it_meant(make_harness, product_id: str) -> None:
    h = make_harness()
    turn = [price(product_id, 99.0), restock("SKU-008", 100)]
    run_id = started(h, look("SKU-001"), turn, done())

    h.approve_all(run_id)
    report = h.report(run_id)

    assert report["outcome"] == "partial" and "price SKU-001 (blocked)" in report["headline"]


def test_a_refused_write_that_names_no_product_is_still_reported(make_harness) -> None:
    h = make_harness()
    turn = [price("the earbuds", 99.0), restock("SKU-008", 100)]
    run_id = started(h, look("SKU-001"), turn, done())

    h.approve_all(run_id)
    report = h.report(run_id)

    assert report["outcome"] == "partial"
    assert "price [unrecognised id] (blocked)" in report["headline"]


@pytest.mark.parametrize("product_id", ["SKU-001, SKU-004", "SKU-001 and 004", "SKU-0011"])
def test_a_refused_write_for_something_else_is_not_replaced(make_harness, product_id) -> None:
    h = make_harness()
    turn = [price(product_id, 99.0), price("SKU-001", 99.0)]
    run_id = started(h, look("SKU-001"), turn, done())

    h.approve_all(run_id)

    assert h.report(run_id)["outcome"] == "partial"


def test_writes_that_name_no_product_are_counted_one_by_one(make_harness) -> None:
    h = make_harness()
    unnamed = [restock("the desk lamp", 100), restock("the usb cable", 50)]
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0), *unnamed], done())

    h.approve_all(run_id)

    assert h.report(run_id)["headline"].startswith("1 of 3 attempted changes")


def test_a_corrected_retry_replaces_the_refused_write(make_harness) -> None:
    h = make_harness()
    turns = [price("sku-001", 99.0)], [price("SKU-001", 99.0)]
    run_id = started(h, look("SKU-001"), *turns, done())

    h.approve_all(run_id)

    assert h.report(run_id)["outcome"] == "success"


def test_a_write_without_a_reason_is_not_queued(make_harness) -> None:
    h = make_harness()
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0, reason="  ")], done())

    view = h.wait(run_id)

    assert view["pending_changes"] == []
    assert view["blocked_by_policy"][0]["violations"] == ["invalid_input"]


@pytest.mark.parametrize(
    ("refused", "claim"),
    [
        (price("SKU-001", 20.0), "Orders fell 30% after the hike."),
        (restock("SKU-001", 9000), "We are losing $378,000 a week."),
    ],
)
def test_a_limit_refusal_does_not_make_other_figures_typeable(
    make_harness, refused: tuple[str, dict[str, Any]], claim: str
) -> None:
    h = make_harness()
    retry = price("SKU-001", 99.0, reason=claim)
    run_id = started(h, look("SKU-001"), [refused], [retry], done())

    assert h.wait(run_id)["pending_changes"] == []


# --- what the reviewer is shown ------------------------------------------------------------------


def test_the_reviewer_sees_the_reason_and_the_evidence_it_cites(make_harness) -> None:
    h = make_harness()
    proposal = [price("SKU-001", 99.0, reason="It now costs {q2.price}.")]

    run_id = started(h, look("SKU-001"), look("SKU-001"), proposal, done())
    [change] = h.wait(run_id)["pending_changes"]

    assert change["reason"] == "It now costs 139."
    assert [e["ref"] for e in change["evidence"]] == ["q1", "q2"]


def test_the_reviewers_figures_match_the_seed(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 99.0), status("SKU-014", "active"), restock("SKU-008", 100)]
    run_id = started(h, look("SKU-001"), changes, done())
    rows = sorted(
        (r for r in build_seed_metrics() if r.product_id == "SKU-008"), key=lambda r: r.date
    )
    daily = sum(r.orders for r in rows[-7:]) / 7

    seen = {c["kind"]: c["impact"] for c in h.wait(run_id)["pending_changes"]}

    assert seen["price"] == {
        "change_pct": -28.8,
        "unit_cost": 42.0,
        "stock": 310,
        "margin_pct_after": round((99 - 42) / 99 * 100, 1),
    }
    assert seen["status"] == {"stock": 240}
    assert seen["restock"] == {
        "order_total": 2800.0,
        "stock": 105,
        "stock_after_delivery": 205,
        "avg_daily_orders_7d": round(daily, 1),
        "days_of_cover_now": round(105 / daily, 1),
        "days_of_cover_after": round(205 / daily, 1),
    }
    edit = {"proposal_id": "P3", "action": "edit", "value": 150}
    view = h.review(run_id, edit).json()
    assert view["decided_changes"][0]["impact"]["days_of_cover_after"] == round(255 / daily, 1)


def test_one_pending_change_per_target(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 105.0), price("SKU-001", 99.0)]

    run_id = started(h, look("SKU-001"), changes, done())

    assert [c["value"] for c in h.wait(run_id)["pending_changes"]] == [99.0]


def test_two_kinds_of_change_to_one_product_are_both_kept(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-014", 55.0), status("SKU-014", "active")]

    run_id = started(h, look("SKU-014"), changes, done())

    assert [c["kind"] for c in h.wait(run_id)["pending_changes"]] == ["price", "status"]


@pytest.mark.parametrize(
    "script",
    [
        pytest.param([call("propose_price_change", product_id="SKU-001", new_price=99.0,
                           evidence=[])], id="no-evidence"),
        pytest.param([price("SKU-001", 99.0, reason="It costs {q2.price}.")], id="other-product"),
    ],
)  # fmt: skip
def test_a_proposal_without_usable_evidence_is_not_queued(make_harness, script) -> None:
    h = make_harness()

    run_id = started(h, look("SKU-001"), look("SKU-014"), script, done())

    assert h.wait(run_id)["pending_changes"] == []


def test_a_reason_may_quote_the_limit_the_policy_computed(make_harness) -> None:
    h = make_harness()
    retry = restock("SKU-008", 150)
    retry[1]["reason"] = "One order can hold at most 178 units; 150 is enough."

    run_id = started(h, look("SKU-008"), [restock("SKU-008", 400)], [retry], done())

    assert [c["value"] for c in h.wait(run_id)["pending_changes"]] == [150]


def test_a_superseded_value_cannot_be_typed(make_harness) -> None:
    h = make_harness()
    changes = [price("SKU-001", 105.0), price("SKU-001", 99.0)]
    wrong = done("Set SKU-001 to 105.")

    run_id = started(h, look("SKU-001"), changes, wrong, wrong, wrong)

    assert h.wait(run_id)["diagnosis"]["summary"] == "Set SKU-001 to [unverified]."


def test_refused_text_is_never_published_in_place_of_a_value_or_ref(make_harness) -> None:
    h = make_harness()
    prose = "Revenue fell 99% so set it by hand"
    odd_value = price("SKU-001", 99.0)
    odd_value[1]["new_price"] = prose

    run_id = started(h, look("SKU-001"), [odd_value, price("SKU-001", 99.0, ref=prose)], done())
    blocked = h.wait(run_id)["blocked_by_policy"]

    assert [b["value"] for b in blocked] == ["(not a value)", 99.0]
    assert "(not a ref)" in blocked[1]["message"] and "99%" not in str(blocked)


def test_the_summary_may_type_a_proposed_value_but_not_its_statistics(make_harness) -> None:
    h = make_harness()
    finding = {"product_id": "SKU-001", "issue": "price_increase", "evidence": ["q1"]}
    findings = [finding | {"explanation": "At 99 the margin is 57.6%."}]
    wrong = done("Set SKU-001 to 99 for a 57.6% margin.", findings)

    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0)], wrong, wrong, wrong)
    diagnosis = h.wait(run_id)["diagnosis"]

    assert diagnosis["summary"] == "Set SKU-001 to 99 for a [unverified]% margin."
    assert diagnosis["findings"][0]["explanation"] == "At 99 the margin is 57.6%."


def test_every_row_that_can_be_cited_is_shown(make_harness) -> None:
    h = make_harness()
    query = ("run_sql", {"query": "SELECT date, orders FROM metrics"})

    run_id = started(h, [query], done("The last one shown: {q1[59].orders}."))
    view = h.wait(run_id)

    assert len(view["diagnosis"]["evidence"]["q1"]["rows"]) == 60
    assert view["diagnosis"]["evidence"]["q1"]["truncated"] is True


def test_the_run_still_shows_what_was_cut_and_what_a_decided_change_cited(make_harness) -> None:
    h = make_harness()
    typed = done("Orders fell 30 points.")
    run_id = started(h, look("SKU-001"), [price("SKU-001", 99.0)], typed, typed, typed)

    view = h.approve_all(run_id)

    assert view["diagnosis"]["withheld"] == ["'30' was typed directly; cite a tool result cell"]
    assert set(view["decided_changes"][0]["evidence"]) <= set(view["diagnosis"]["evidence"])


# --- what the model is told ------------------------------------------------------------------------


def test_the_model_is_told_what_really_happened(make_harness) -> None:
    h = make_harness(silent_price_fail_mode="always")
    changes = [price("SKU-001", 99.0), status("SKU-014", "active"), restock("SKU-008", 100)]
    run_id = started(h, look("SKU-001"), changes, done(), done())
    decisions = (
        {"proposal_id": "P1", "action": "approve"},
        {"proposal_id": "P2", "action": "reject", "comment": "Leave it."},
        {"proposal_id": "P3", "action": "edit", "value": 50},
    )

    h.review(run_id, *decisions)
    h.wait(run_id, "completed")
    feedback = h.llm.seen[-1][-1]["content"][0]["text"]

    assert "P1 price SKU-001 -> 99.0: failed" in feedback and "never showed it" in feedback
    assert "P2 status SKU-014 -> active: rejected" in feedback
    assert "changed your value 100 to 50" in feedback


def test_the_model_is_told_when_a_result_is_truncated(make_harness) -> None:
    h = make_harness()

    run_id = started(h, [("run_sql", {"query": "SELECT * FROM metrics"})], done())

    assert "truncated" in h.events(run_id, "tool_call")[0]["output"]


def test_token_usage_adds_up(make_harness) -> None:
    h = make_harness()

    run_id = started(h, look("SKU-001"), done())

    assert h.report(run_id)["usage"]["llm_calls"] == 2
