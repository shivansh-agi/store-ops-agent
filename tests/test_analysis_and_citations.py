from __future__ import annotations

import contextlib
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from evals import graders, oracle
from store_agent.analysis import AnalysisDB, QueryError
from store_agent.citations import render
from store_agent.models import Evidence, Run
from store_agent.store import StoreError, StoreReader
from store_api.app import create_app as create_store_app
from store_api.models import FaultConfig


@pytest.fixture(scope="module")
def db() -> AnalysisDB:
    client = TestClient(create_store_app(FaultConfig(rate_limit_every=0)))
    return AnalysisDB.from_store(StoreReader(client))


def test_queries_run_repeatedly(db: AnalysisDB) -> None:
    for _ in range(3):
        assert db.query("SELECT COUNT(*) AS n FROM metrics").rows == [[600]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM products",
        "UPDATE products SET price = 1",
        "DROP TABLE products",
        "PRAGMA database_list",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT load_extension('x') FROM products",
        "CREATE TEMP TABLE t AS SELECT * FROM products",
        "SELECT 1 FROM products; DELETE FROM products",
        "SELECT randomblob(1000000000) FROM products",
        "SELECT 63.7 AS invented",  # reads no table: the model cannot mint its own figure
        "SELECT value AS v FROM json_each('[1]')",
        "SELECT name FROM sqlite_master",
        "SELECT id AS a, name AS a FROM products",
    ],
)
def test_sandbox_refuses(db: AnalysisDB, sql: str) -> None:
    with pytest.raises(QueryError):
        db.query(sql)
    assert db.query("SELECT COUNT(*) AS n FROM products").rows == [[20]]


@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM t) SELECT MAX(n) FROM t",
        "SELECT COUNT(*) AS n FROM metrics a, metrics b, metrics c, metrics d",
    ],
)
def test_runaway_queries_time_out(sql: str) -> None:
    client = TestClient(create_store_app(FaultConfig(rate_limit_every=0)))
    fast = AnalysisDB.from_store(StoreReader(client))
    fast._timeout_s = 0.3
    with pytest.raises(QueryError, match="time limit"):
        fast.query(sql)


def test_sql_sees_exactly_the_seed_data(db: AnalysisDB) -> None:
    rows = db.query("SELECT id, price, unit_cost, stock, status FROM products ORDER BY id").rows

    seed = sorted(oracle.PRODUCTS.values(), key=lambda p: p.id)
    assert rows == [[p.id, p.price, p.unit_cost, p.stock, p.status] for p in seed]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name LIKE ('%' || printf('%.*c', 200, 'a') || 'b') AS x FROM products",
        (
            "SELECT printf('%.*c', 99000, 'a') LIKE "
            "('%' || printf('%.*c', 24000, 'a') || 'b') AS x FROM products LIMIT 1"
        ),
    ],
)
def test_one_instruction_cannot_outrun_the_time_limit(db: AnalysisDB, sql: str) -> None:
    started = time.monotonic()
    with contextlib.suppress(QueryError):
        db.query(sql)
    assert time.monotonic() - started < 1


def test_large_results_are_truncated_and_flagged(db: AnalysisDB) -> None:
    result = db.query("SELECT * FROM metrics")
    assert len(result.rows) == 60 and result.truncated


def test_product_ids_cannot_rewrite_the_url() -> None:
    reader = StoreReader(TestClient(create_store_app(FaultConfig())))
    for bad in ("../admin/reset", "SKU-001/price", "SKU-001?x=1", ""):
        with pytest.raises(StoreError, match="invalid product id"):
            reader.product(bad)


EVIDENCE = {
    "q1": Evidence(ref="q1", tool="run_sql", input={}, rows=[{"drop_pct": 18.81, "base": 16225.37}])
}


def test_placeholders_are_filled_from_tool_results() -> None:
    result = render("Revenue fell {q1.drop_pct}% from ${q1[0].base} a day.", EVIDENCE)
    assert result.ok and result.text == "Revenue fell 18.81% from $16,225.37 a day."
    assert result.refs == ["q1"]


@pytest.mark.parametrize(
    ("text", "published"),
    [
        ("Revenue fell 20%.", "Revenue fell [unverified]%."),
        (
            "Fell {q1.drop_pct}%, about 3,000 dollars.",
            "Fell 18.81%, about [unverified] dollars.",
        ),
        ("See {q9.drop_pct}.", "See [unverified]."),
        ("See {q1.missing}.", "See [unverified]."),
        ("See {q1[²].base}.", "See [unverified]."),
        ("In November 12,450 dollars.", "In November [unverified] dollars."),
        ("See {q1[5].base} and {q1.base}.", "See [unverified] and 16,225.37."),
        ("See { q1.base }.", "See [unverified]."),
        ("See {q1[0].base and 57 more.", "See [unverified] and [unverified] more."),
        # A placeholder inside a malformed one: the cuts overlap.
        ("Lost {q1 {q1.base} 9000} dollars.", "Lost [unverified] dollars."),
        ("Price {q1 {q1.base} 45} today.", "Price [unverified] today."),
    ],
)
def test_untraceable_figures_are_reported_and_cut_out(text: str, published: str) -> None:
    result = render(text, EVIDENCE)

    assert not result.ok
    assert result.text == published


PRODUCTS = {
    "SKU-001": "AeroPod Pro Wireless Earbuds",
    "SKU-008": "Luma Desk Lamp Pro",
    "SKU-010": "GaN 65W Dual-Port Wall Charger",
    "SKU-014": "ErgoStand Aluminum Laptop Riser",
    "SKU-019": "Braided USB-C Cable 2m",
}


NOT_FIGURES = [
    "SKU-001 changed in CHG-003 on 2026-11-20T06:00:00Z (see q1).",
    "Compare Nov 1-19 with Nov 21 to 30, 2026, using a 7-day average over the last 10 days.",
    "2 causes: (1) price and (2) visibility.",
    "The GaN 65W Dual-Port Wall Charger is nearly out.",
    "The 65W charger held steady.",
    "Fell in the final 10 days and between November 21 and 30, not From 1 to 20 November.",
    "The change on Nov 20 at 06:00 UTC is the #1 driver of a top-3 product.",
    "Two causes: 1) the price and 2) the listing.",
    "**1. Price rise.** SKU-001 was repriced.\n### 2) Hidden listing.",
    "Hidden on the 22nd, after the 20th of November, between 20 and 22 November.",
    "Changed at 06:00 on Nov 20.",
    "The 2m cable is out of stock, so is the Cable 2m.",
    "Revenue fell against the Nov 1-19 daily average.",
    "Two changes on Nov 20 and 22 explain the fall.",
    "It was hidden on the 20th and 22nd.",
    "The Nov 20th and 22nd changes explain it.",
    "Both Nov 3 and 4 saw dips.",
    "This is driven by (1) a price rise and (2) a stockout.",
    "Two things happened — (1) price; (2) stock.",
    "Conversion fell compared to last 14 days, on last 5 days of data.",
    "Orders held in the last 7 days, unlike vs last 14 days. Last 10 days: flat.",
    "Two causes: 1) the price rose. 2) the listing was hidden.",
    "Two causes — 1) the price, then 2) the listing.",
    "(1) The price rose; (2) the listing was hidden.",
    "At the current 7-day sales rate it runs out soon.",
]


@pytest.mark.parametrize("text", NOT_FIGURES)
def test_identifiers_dates_and_names_are_not_figures(text: str) -> None:
    assert render(text, EVIDENCE, products=PRODUCTS).problems == []


DISGUISED_FIGURES = [
    "Margin 62% was lost.",
    "Decreased 18% overall.",
    "Declining 45% since.",
    "Markdown 40% is needed.",
    "Margin 62 to 41.",
    "In Nov 64% of it vanished.",
    "May 30% fewer.",
    "Dec 99 units left.",
    "Mar 3.5 points.",
    "Lost USD1200.",
    "Revenue fell 30%.",
    "We lose $5,000 a day.",
    "Down 30% and hitting our limit.",
    "See {q1.drop-pct}.",
    "See {q1}.",
    "The last 45 units are going.",
    "Only a 3-day supply is left.",
    "Orders fell to 42. Act now.",
    "Only a handful are left (45).",
    "We lost 250 products.",
    "Margin is down USD-45 a unit.",
    "We lose USD3k a day.",
    "We sold 18 Marginal units.",
    "Orders fell after Nov 20 to 12 a day.",
    "From Nov 22 to 17 orders a day were lost.",
    "The top 45% of sellers.",
    "Ranked #45 now.",
    "Orders fell after Nov 20 to 12.",
    "Sales went on Nov 20 to 12 on average.",
    "It will sell out within the next 2 days.",
    "The last 2 days of stock remain.",
    "9 products are about to run out.",
    "SKU-001 is in the top 1% of earners.",
    "It runs out soon (days of cover: 1).",
    "The change cost about 1.5m in lost revenue.",
    "Lost sales are roughly USD 2M a year.",
    "At the current rate the lamp stock will last 9 days.",
    "Only enough stock to last 2 days.",
    "SKU-008 will last 1 week.",
    "Sales collapsed (AeroPod Pro (SKU-001), daily orders now: 2).",
    "The lamp has very few days of cover (9).",
    "Only (7) units are left.",
    "Expect a 9-day delivery window.",
    "Since Nov 1 - 25 units sold.",
    "Price rose Nov 2\n- 7 SKUs are affected.",
    "The price rose on Nov 2 — 14 days of cover remain.",
    "The price rose on Nov 14 and 28 days of stock remain.",
    "Traffic fell on Nov 19 and 30 sales were lost.",
    "Orders fell to (7) a day.",
    "Stock is nearly gone — (2) units.",
    "We kept (7) the bestsellers.",
    "SKU-008 2) units are left.",
    "SKU-001 last 2 weeks.",
]


@pytest.mark.parametrize("text", DISGUISED_FIGURES)
def test_figures_in_disguise_are_still_figures(text: str) -> None:
    assert not render(text, EVIDENCE, products=PRODUCTS).ok


@pytest.mark.parametrize(
    "text",
    [
        "Changed on 20 November 2026 and again on Sept. 3.",
        "Since Nov 20, compare Aug 1-19.",
        "In Q4 a B2B buyer left.",
        "That is within the 30% limit.",
        "Under the $5,000 restock limit.",
        "Orders are capped at $5000.",
        "A 30% price-change limit applies.",
        "Inside the 30% single-step price-change limit and the $5,000 per-order budget.",
        "That stays within the 30% policy limit.",
        "A price can move at most 30% per step, costing no more than $5,000.",
    ],
)
def test_dates_and_named_limits_are_not_figures(text: str) -> None:
    assert render(text, EVIDENCE).problems == []


def total_of(query: str) -> Evidence:
    return Evidence(ref="q1", tool="run_sql", input={"query": query}, rows=[{"units": 349}])


@pytest.mark.parametrize(
    "condition",
    [
        "product_id = 'SKU-008'",
        "product_id = 'SKU-008' AND orders IS NOT NULL",
        "product_id = 'SKU-008' AND date NOT BETWEEN '2026-11-21' AND '2026-11-30'",
        "'SKU-008' = product_id",
        "product_id LIKE 'SKU-008'",
        "product_id IN ('SKU-008')",
    ],
)
def test_total_about_another_product_cannot_be_cited(condition: str) -> None:
    total = total_of(f"SELECT SUM(orders) AS units FROM metrics WHERE {condition}")

    result = render("Sold {q1.units}.", {"q1": total}, products=PRODUCTS, subject="SKU-001")

    assert result.problems == ["{q1.units} is a row about SKU-008, not SKU-001"]
    assert result.text == "Sold [unverified]."


@pytest.mark.parametrize(
    "query",
    [
        "SELECT SUM(orders) AS units FROM metrics WHERE product_id != 'SKU-008'",
        "SELECT SUM(orders) AS units FROM metrics WHERE NOT (product_id = 'SKU-008')",
        "SELECT SUM(orders) AS units FROM metrics WHERE product_id = 'SKU-008' OR 1",
        "SELECT SUM(CASE WHEN product_id = 'SKU-008' THEN 0 ELSE orders END) AS units FROM metrics",
    ],
)
def test_a_store_total_can_be_cited_for_any_product(query: str) -> None:
    result = render("Sold {q1.units}.", {"q1": total_of(query)}, subject="SKU-001")

    assert result.ok


def test_a_total_over_several_products_is_not_one_products_figure() -> None:
    where = "product_id IN ('SKU-001', 'SKU-008')"
    total = total_of(f"SELECT SUM(orders) AS units FROM metrics WHERE {where}")

    result = render("Sold {q1.units}.", {"q1": total}, products=PRODUCTS, subject="SKU-001")

    assert result.problems == ["{q1.units} is a row about SKU-001, SKU-008, not SKU-001 alone"]
    assert render("Sold {q1.units}.", {"q1": total}, products=PRODUCTS).ok  # fine for the store


def test_values_code_already_knows_may_be_typed() -> None:
    assert render("Restore $99 from $139.", EVIDENCE, known_values=[99.0, 139.0]).ok


ROWS = {
    "q1": Evidence(
        ref="q1",
        tool="run_sql",
        input={},
        rows=[{"product_id": "SKU-001", "rev": 3173}, {"product_id": "SKU-014", "rev": 1746}],
    ),
    "q2": Evidence(
        ref="q2",
        tool="run_sql",
        input={},
        rows=[{"name": "ErgoStand Aluminum Laptop Riser", "rev": 1746}],
    ),
}


def test_rows_can_be_cited_by_product() -> None:
    result = render("Was {q1[SKU-014].rev}.", ROWS, products=PRODUCTS, subject="SKU-014")

    assert result.ok and result.text == "Was 1,746."


@pytest.mark.parametrize(("placeholder", "owner"), [("q1.rev", "SKU-001"), ("q2.rev", "SKU-014")])
def test_citing_another_products_row_is_refused(placeholder: str, owner: str) -> None:
    result = render(f"Was {{{placeholder}}}.", ROWS, products=PRODUCTS, subject="SKU-008")

    assert result.problems == [f"{{{placeholder}}} is a row about {owner}, not SKU-008"]


def test_identifiers_with_digits_are_not_figures() -> None:
    assert render("Changed by catalog_import_v2 (job v3).", ROWS).ok


def one_result(*rows: dict) -> dict[str, Evidence]:
    return {"q1": Evidence(ref="q1", tool="run_sql", input={}, rows=list(rows))}


def test_a_row_selector_too_long_to_be_a_position_is_refused() -> None:
    assert render(f"{{q1[{'9' * 5000}].base}}", EVIDENCE).text == "[unverified]"


def test_a_row_selector_that_matches_two_rows_is_refused() -> None:
    rows = one_result({"product_id": "SKU-001", "n": 3}, {"product_id": "SKU-001", "n": 9})

    assert not render("{q1[SKU-001].n}", rows).ok


def test_a_typed_number_must_match_exactly_and_cited_ones_keep_their_precision() -> None:
    assert not render("Restore $99.4 now.", {}, known_values=[99.0]).ok
    assert render("{q1.rate}", one_result({"rate": 0.0345})).text == "0.0345"


def test_a_result_too_large_for_the_model_is_refused(db: AnalysisDB) -> None:
    wide = ", ".join(f"printf('%.*c', 300, 'x') AS c{i}" for i in range(20))

    with pytest.raises(QueryError, match="too large"):
        db.query(f"SELECT {wide} FROM metrics")


def test_an_infinite_value_is_text_so_that_the_api_can_serve_it(db: AnalysisDB) -> None:
    assert db.query("SELECT price * 1e999 AS x FROM products LIMIT 1").rows == [["inf"]]


def graded_by_the_eval(text: str) -> bool:
    """Whether the eval's own figure grader passes a summary that no tool result backs."""
    run = Run(id="r", request="x", created_at="now", summary=text)
    session = SimpleNamespace(service=SimpleNamespace(get=lambda _: run))
    return graders.every_figure_traced(session, "r").passed


# A broken citation is not a figure, so only typed text is compared.
@pytest.mark.parametrize("text", [t for t in DISGUISED_FIGURES if "{" not in t])
def test_the_eval_grader_sees_the_same_disguised_figures(text: str) -> None:
    assert not graded_by_the_eval(text)


@pytest.mark.parametrize("text", NOT_FIGURES)
def test_the_eval_grader_accepts_the_same_plain_text(text: str) -> None:
    assert graded_by_the_eval(text)
