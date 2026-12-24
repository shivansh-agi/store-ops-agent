"""Deterministic write policy. Pure functions: no I/O, no model involvement.

Every tool call is classified at dispatch:
- ALLOW: reads, analysis and report submission
- BLOCK: a write that violates a rule below (the model is told why)
- ASK:   every other write; it is queued and runs only after a human approves it

The same rules run again when a reviewer approves or edits, and once more immediately before the
write, against freshly read store state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from store_api.models import Product, RestockOrder

MAX_PRICE_CHANGE_PCT = 30
MAX_RESTOCK_COST_USD = 5_000


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    BLOCK = "block"


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


@dataclass(frozen=True)
class Facts:
    """The store state a change is judged against."""

    product: Product
    # Price when the run started: stops a price being walked down over several review rounds.
    run_start_price: float
    open_orders: list[RestockOrder] = field(default_factory=list)


def cents(amount: float) -> int:
    """Money is compared in integer cents so that limits are exact."""
    return round(amount * 100)


def quotable(facts: Facts) -> list[float]:
    """The product's figures that a refusal may state, which a later reason may then repeat."""
    unit_cost = cents(facts.product.unit_cost)
    affordable = [MAX_RESTOCK_COST_USD * 100 // unit_cost] if unit_cost > 0 else []
    product = facts.product
    return [product.unit_cost, product.supplier_max_restock, facts.run_start_price, *affordable]


def check_price(new_price: float, facts: Facts) -> list[Violation]:
    if not math.isfinite(new_price) or new_price <= 0:
        return [Violation("invalid_value", f"price must be a positive number, got {new_price}")]
    # The store rounds to 2 decimals, so a sub-cent price would be checked as one number and
    # stored as another (40.595 passes a 30% floor, 40.59 does not).
    if abs(new_price * 100 - cents(new_price)) > 1e-6:
        return [Violation("invalid_value", f"price has fractions of a cent: {new_price}")]

    product = facts.product
    new, current, start = cents(new_price), cents(product.price), cents(facts.run_start_price)
    found = []
    if new == current:
        found.append(Violation("no_change", f"price is already {product.price:.2f}"))
    if new < cents(product.unit_cost):
        found.append(
            Violation("below_unit_cost", f"price is below unit cost {product.unit_cost:.2f}")
        )
    if abs(new - current) * 100 > MAX_PRICE_CHANGE_PCT * current:
        message = f"changes the price {product.price:.2f} by more than {MAX_PRICE_CHANGE_PCT}%"
        found.append(Violation("price_step_limit", message))
    elif abs(new - start) * 100 > MAX_PRICE_CHANGE_PCT * start:
        message = (
            f"more than {MAX_PRICE_CHANGE_PCT}% away from the price when the run started "
            f"({start / 100:.2f})"
        )
        found.append(Violation("run_price_limit", message))
    if new < current and product.stock == 0:
        found.append(
            Violation("out_of_stock_discount", "cannot discount a product that is out of stock")
        )
    return found


def check_status(new_status: str, facts: Facts) -> list[Violation]:
    if new_status not in ("active", "hidden"):
        return [Violation("invalid_value", f"status must be active or hidden, got {new_status!r}")]
    if new_status == facts.product.status:
        return [Violation("no_change", f"status is already {new_status}")]
    return []


def check_restock(quantity: int, facts: Facts) -> list[Violation]:
    product = facts.product
    if quantity < 1:
        return [Violation("invalid_value", f"quantity must be at least 1, got {quantity}")]
    found = []
    if quantity > product.supplier_max_restock:
        message = f"above the supplier maximum of {product.supplier_max_restock} units"
        found.append(Violation("supplier_max", message))
    total = quantity * cents(product.unit_cost)
    if total > MAX_RESTOCK_COST_USD * 100:
        affordable = MAX_RESTOCK_COST_USD * 100 // cents(product.unit_cost)
        message = (
            f"order total ${total / 100:,.2f} exceeds the ${MAX_RESTOCK_COST_USD:,} limit "
            f"(at most {affordable} units)"
        )
        found.append(Violation("restock_cost_limit", message))
    if facts.open_orders:
        ids = ", ".join(order.id for order in facts.open_orders)
        message = f"an open restock order already exists ({ids})"
        found.append(Violation("open_order_exists", message))
    return found
