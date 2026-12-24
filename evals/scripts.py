"""Building blocks for scripted (no-model) runs: each call below is one tool call."""

from __future__ import annotations

from typing import Any

Call = tuple[str, dict[str, Any]]


def look(product_id: str) -> list[Call]:
    """Read a product. The first read of a run gets ref q1."""
    return [("get_product", {"product_id": product_id})]


def price(product_id: str, new_price: float, ref: str = "q1", reason: str = "Fix it.") -> Call:
    args = {"product_id": product_id, "new_price": new_price, "reason": reason, "evidence": [ref]}
    return ("propose_price_change", args)


def status(product_id: str, new_status: str, ref: str = "q1") -> Call:
    args = {"product_id": product_id, "status": new_status, "reason": "Fix.", "evidence": [ref]}
    return ("propose_status_change", args)


def restock(product_id: str, quantity: int, ref: str = "q1") -> Call:
    args = {"product_id": product_id, "quantity": quantity, "reason": "Fix.", "evidence": [ref]}
    return ("propose_restock_order", args)


def done(
    summary: str = "Proposed fixes.", findings: list[dict[str, Any]] | None = None
) -> list[Call]:
    return [("submit_report", {"summary": summary, "findings": findings or []})]
