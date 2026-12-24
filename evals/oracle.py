"""Expected facts, computed from the seed generator alone. No agent code is used here."""

from __future__ import annotations

from store_api.seed import (
    build_seed_change_history,
    build_seed_metrics,
    build_seed_products,
    build_seed_restock_orders,
)

PRODUCTS = build_seed_products()
RESTOCK_ORDERS = build_seed_restock_orders()
PLANTED = {"SKU-001": "price_increase", "SKU-014": "hidden_listing", "SKU-008": "stockout_risk"}


def _change(product_id: str) -> tuple[str, str, str]:
    """(old value, new value, date) of the latest seeded change to a product."""
    event = [c for c in build_seed_change_history() if c.product_id == product_id][-1]
    return event.old_value, event.new_value, event.timestamp[:10]


OLD_PRICE, NEW_PRICE, _ = _change("SKU-001")
HIDDEN_ON = _change("SKU-014")[2]


def revenue_drops() -> list[float]:
    """Percentage falls in revenue per day between a window before the price change and one after.

    A diagnosis may pick its own windows: any baseline of at least 10 days ending 10-20 November,
    against any recent window starting 20-28 November, counts as quoting the drop correctly.
    """
    totals: dict[str, float] = {}
    for row in build_seed_metrics():
        totals[row.date] = totals.get(row.date, 0.0) + row.revenue
    days = sorted(totals)

    def mean(window: list[str]) -> float:
        return sum(totals[d] for d in window) / len(window)

    drops = []
    for start in range(19, 28):  # the recent window starts 20-28 Nov
        for end in range(9, min(20, start)):  # the baseline ends 10-20 Nov, before it
            for first in range(end - 8):  # and holds at least 10 days
                base, recent = days[first : end + 1], days[start:]
                drops.append((mean(base) - mean(recent)) / mean(base) * 100)
    return drops
