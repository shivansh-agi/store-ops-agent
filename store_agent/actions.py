"""The three write operations, described once and used by dispatch, review and execution.

Adding a write means: a ``ChangeKind``, one ``WriteAction`` here, its tool in ``tools.py``, its
rules in ``policy.py`` and its method on ``StoreWriter`` in ``store.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from store_agent.models import ChangeKind, Value
from store_agent.policy import Facts, Violation, cents, check_price, check_restock, check_status
from store_agent.store import StoreReader, StoreWriter
from store_agent.tools import NewStatus, Price, Quantity
from store_api.models import Product


@dataclass(frozen=True)
class WriteAction:
    value_field: str  # argument of the propose_* tool that carries the new value
    value_type: TypeAdapter[Any]  # validates a reviewer's edit like the model's own argument
    check: Callable[[Any, Facts], list[Violation]]
    current: Callable[[Product], Value]  # shown to the reviewer
    # What the reviewer should know, computed by code: (product, new value, recent daily orders).
    impact: Callable[[Product, Any, float], dict[str, Any]]
    observe: Callable[[StoreReader, str, str], Value | None]  # (store, product_id, key) -> now
    apply: Callable[[StoreWriter, str, Any, str], object]  # (store, product_id, value, reason)
    attempts: int = 1  # writes to try when the read-back shows nothing changed
    eventually_consistent: bool = False  # poll the read-back before judging


def _price_impact(product: Product, value: float, _daily: float) -> dict[str, Any]:
    new = float(value)
    return {
        "change_pct": round((new - product.price) / product.price * 100, 1),
        "unit_cost": product.unit_cost,
        "margin_pct_after": round((new - product.unit_cost) / new * 100, 1),
        "stock": product.stock,
    }


def _status_impact(product: Product, _value: str, _daily: float) -> dict[str, Any]:
    return {"stock": product.stock}


def _restock_impact(product: Product, value: int, daily: float) -> dict[str, Any]:
    after = product.stock + int(value)
    return {
        "order_total": round(int(value) * product.unit_cost, 2),
        "stock": product.stock,
        "stock_after_delivery": after,
        "avg_daily_orders_7d": round(daily, 1),
        "days_of_cover_now": round(product.stock / daily, 1) if daily else None,
        "days_of_cover_after": round(after / daily, 1) if daily else None,
    }


def _observe_order(store: StoreReader, product_id: str, key: str) -> Value | None:
    orders = store.restock_orders(product_id=product_id)
    return next((o.quantity for o in orders if key in o.reason), None)


ACTIONS: dict[ChangeKind, WriteAction] = {
    ChangeKind.PRICE: WriteAction(
        value_field="new_price",
        value_type=TypeAdapter(Price),
        check=check_price,
        current=lambda product: product.price,
        impact=_price_impact,
        observe=lambda store, pid, _key: store.product(pid).price,
        apply=lambda store, pid, value, reason: store.set_price(pid, value, reason),
        attempts=3,
    ),
    ChangeKind.STATUS: WriteAction(
        value_field="status",
        value_type=TypeAdapter(NewStatus),
        check=check_status,
        current=lambda product: product.status,
        impact=_status_impact,
        observe=lambda store, pid, _key: store.product(pid).status,
        apply=lambda store, pid, value, reason: store.set_status(pid, value, reason),
        eventually_consistent=True,
    ),
    ChangeKind.RESTOCK: WriteAction(
        value_field="quantity",
        value_type=TypeAdapter(Quantity),
        check=check_restock,
        current=lambda product: product.stock,
        impact=_restock_impact,
        observe=_observe_order,
        apply=lambda store, pid, value, reason: store.create_restock_order(pid, value, reason),
    ),
}


def gather_facts(
    store: StoreReader, kind: ChangeKind, product_id: str, run_start_prices: dict[str, float]
) -> Facts:
    """Read, now, everything the policy needs to judge one change."""
    product = store.product(product_id)
    orders = []
    if kind == ChangeKind.RESTOCK:
        orders = store.restock_orders(product_id=product_id, status="open")
    start = run_start_prices.get(product_id, product.price)
    return Facts(product=product, run_start_price=start, open_orders=orders)


def parse_value(kind: ChangeKind, raw: object) -> Value:
    """Type-check a reviewer's edited value with the type the model's value went through."""
    action = ACTIONS[kind]
    try:
        value: Value = action.value_type.validate_python(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid {action.value_field}: {exc.errors()[0]['msg']}") from exc
    return value


def same_value(left: Value | None, right: Value | None) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        if isinstance(left, int | float) and isinstance(right, int | float):
            return cents(left) == cents(right)
        return False
    return left == right
