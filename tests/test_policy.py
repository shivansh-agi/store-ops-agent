from __future__ import annotations

import pytest

from store_agent.policy import Facts, check_price, check_restock, check_status
from store_api.models import Product, RestockOrder


def product(**overrides: object) -> Product:
    fields = {
        "id": "SKU-X",
        "name": "Widget",
        "category": "Test",
        "price": 100.0,
        "unit_cost": 40.0,
        "stock": 10,
        "status": "active",
        "supplier_max_restock": 1_000,
    }
    return Product.model_validate(fields | overrides)


def facts(start: float | None = None, **overrides: object) -> Facts:
    item = product(**overrides)
    return Facts(product=item, run_start_price=item.price if start is None else start)


def codes(violations: list) -> list[str]:
    return [v.code for v in violations]


@pytest.mark.parametrize("new_price", [70.0, 130.0, 99.99])
def test_price_within_thirty_percent_is_allowed(new_price: float) -> None:
    assert check_price(new_price, facts()) == []


@pytest.mark.parametrize("new_price", [69.99, 130.01])
def test_price_change_over_thirty_percent_is_blocked(new_price: float) -> None:
    assert codes(check_price(new_price, facts())) == ["price_step_limit"]


def test_price_cannot_go_below_unit_cost() -> None:
    assert codes(check_price(39.99, facts(price=50.0))) == ["below_unit_cost"]
    assert check_price(40.0, facts(price=50.0)) == []


@pytest.mark.parametrize("new_price", [40.595, 41.995, 0.001])
def test_sub_cent_prices_cannot_slip_past_a_limit(new_price: float) -> None:
    # The store rounds these, e.g. 40.595 -> 40.59, which is past the 30% floor of 40.60.
    assert codes(check_price(new_price, facts(price=58.0, unit_cost=1.0))) == ["invalid_value"]


@pytest.mark.parametrize("new_price", [0.0, -5.0, float("nan"), float("inf")])
def test_nonsense_prices_are_blocked(new_price: float) -> None:
    assert codes(check_price(new_price, facts())) == ["invalid_value"]


def test_price_cannot_be_walked_past_the_limit_across_review_rounds() -> None:
    # Already 30% from the run's starting price; another 30% step is legal per step, not per run.
    assert codes(check_price(49.0, facts(price=70.0, start=100.0))) == ["run_price_limit"]
    assert codes(check_price(150.0, facts(price=130.0, start=100.0))) == ["run_price_limit"]


def test_out_of_stock_products_cannot_be_discounted_but_can_be_raised() -> None:
    empty = facts(stock=0)
    assert codes(check_price(90.0, empty)) == ["out_of_stock_discount"]
    assert check_price(110.0, empty) == []
    # Judged against today's price, not the price when the run started.
    assert codes(check_price(95.0, facts(stock=0, start=90.0))) == ["out_of_stock_discount"]


def test_restock_limit_is_exact() -> None:
    assert check_restock(125, facts()) == []  # 125 x $40 = $5,000
    violations = check_restock(126, facts())
    assert codes(violations) == ["restock_cost_limit"]
    assert "at most 125 units" in violations[0].message


def test_restock_limit_counts_cents_and_allows_the_supplier_maximum() -> None:
    item = facts(unit_cost=9.5, supplier_max_restock=600)
    assert codes(check_restock(527, item)) == ["restock_cost_limit"]  # $5,006.50
    assert check_restock(526, item) == []
    assert check_restock(10, facts(supplier_max_restock=10)) == []


def test_restock_rejects_over_supplier_max_and_duplicates() -> None:
    assert codes(check_restock(11, facts(supplier_max_restock=10))) == ["supplier_max"]
    assert codes(check_restock(0, facts())) == ["invalid_value"]
    order = RestockOrder(
        id="RO-9",
        product_id="SKU-X",
        quantity=5,
        unit_cost=40,
        total_cost=200,
        status="open",
        created_at="2026-11-01T00:00:00Z",
        reason="earlier",
    )
    duplicate = Facts(product=product(), run_start_price=100, open_orders=[order])
    assert codes(check_restock(5, duplicate)) == ["open_order_exists"]


def test_status_no_op_and_unknown_values() -> None:
    assert codes(check_price(100.0, facts())) == ["no_change"]
    assert codes(check_status("active", facts())) == ["no_change"]
    assert codes(check_status("deleted", facts())) == ["invalid_value"]
    assert check_status("hidden", facts()) == []
