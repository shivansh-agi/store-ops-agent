"""HTTP client for the store API.

Reads and writes live in separate classes on purpose: the agent loop is only ever handed a
``StoreReader``, so there is no code path from a model tool call to a store mutation.
``StoreWriter`` is used by the executor, which only runs human-approved proposals.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

from store_api.models import ChangeEvent, DailyMetric, Product, ProductStatus, RestockOrder

PRODUCT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"
RetryHook = Callable[[dict[str, Any]], None]
Model = TypeVar("Model", bound=BaseModel)


class StoreError(Exception):
    """A store call failed.

    ``maybe_applied`` is True when a write may have reached the store (timeout or 5xx), which
    means it must not be blindly sent again.
    """

    def __init__(
        self, message: str, *, status: int | None = None, maybe_applied: bool = False
    ) -> None:
        super().__init__(message)
        self.status = status
        self.maybe_applied = maybe_applied


class StoreReader:
    """Read-only access to the store, with bounded retries and exponential backoff."""

    def __init__(
        self,
        client: httpx2.Client,
        *,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        on_retry: RetryHook | None = None,
    ) -> None:
        self._client = client
        self._max_retries = max_retries
        self._sleep = sleep
        self._on_retry = on_retry

    def products(self) -> list[Product]:
        return _parse_list(Product, self._request("GET", "/products"))

    def product(self, product_id: str) -> Product:
        return _parse(Product, self._request("GET", _product_path(product_id)))

    def metrics(self) -> list[DailyMetric]:
        return _parse_list(DailyMetric, self._request("GET", "/metrics"))

    def change_history(self) -> list[ChangeEvent]:
        return _parse_list(ChangeEvent, self._request("GET", "/change-history"))

    def restock_orders(
        self, product_id: str | None = None, status: str | None = None
    ) -> list[RestockOrder]:
        params = _drop_none(product_id=product_id, status=status)
        return _parse_list(RestockOrder, self._request("GET", "/restock-orders", params=params))

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        idempotent_read = method == "GET"
        for attempt in range(self._max_retries + 1):
            can_retry = attempt < self._max_retries
            try:
                response = self._client.request(method, path, **kwargs)
            except httpx2.RequestError as exc:  # transport, decoding, redirects
                if idempotent_read and can_retry:
                    self._backoff(method, path, attempt, f"request error: {exc}")
                    continue
                raise StoreError(
                    f"{method} {path} failed: {exc}", maybe_applied=not idempotent_read
                ) from exc

            status = response.status_code
            # The rate limiter rejects before the handler runs, so a 429 is safe to repeat even
            # for writes. A 5xx is only repeated for reads.
            if can_retry and (status == 429 or (status >= 500 and idempotent_read)):
                retry_after = response.headers.get("Retry-After")
                self._backoff(method, path, attempt, f"HTTP {status}", retry_after)
                continue
            if status >= 400:
                raise StoreError(
                    f"{method} {path} returned {status}: {_error_detail(response)}",
                    status=status,
                    maybe_applied=status >= 500 and not idempotent_read,
                )
            try:
                return response.json()
            except ValueError as exc:
                message = f"{method} {path} returned {status} without valid JSON"
                raise StoreError(message, maybe_applied=not idempotent_read) from exc
        raise AssertionError("unreachable: the last attempt always returns or raises")

    def _backoff(
        self, method: str, path: str, attempt: int, reason: str, retry_after: str | None = None
    ) -> None:
        wait = min(0.5 * 2**attempt, 8.0)
        if retry_after and retry_after.isdigit():
            # Capped: a huge value would park the thread that holds the write lock.
            wait = max(wait, min(float(retry_after), 60.0))
        if self._on_retry:
            event = {"method": method, "path": path, "attempt": attempt + 1}
            self._on_retry({**event, "reason": reason, "wait_s": wait})
        self._sleep(wait)


class StoreWriter(StoreReader):
    """Adds the three mutations. Only the executor holds one of these."""

    def set_price(self, product_id: str, price: float, reason: str) -> None:
        body = {"price": price, "reason": reason}
        self._request("PATCH", f"{_product_path(product_id)}/price", json=body)

    def set_status(self, product_id: str, status: ProductStatus, reason: str) -> None:
        body = {"status": status, "reason": reason}
        self._request("PATCH", f"{_product_path(product_id)}/status", json=body)

    def create_restock_order(self, product_id: str, quantity: int, reason: str) -> RestockOrder:
        body = {"product_id": product_id, "quantity": quantity, "reason": reason}
        created = self._request("POST", "/restock-orders", json=body)
        return _parse(RestockOrder, created, maybe_applied=True)


def _parse(model: type[Model], data: Any, *, maybe_applied: bool = False) -> Model:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        message = f"the store returned an unexpected {model.__name__} payload"
        raise StoreError(message, maybe_applied=maybe_applied) from exc


def _parse_list(model: type[Model], data: Any) -> list[Model]:
    if not isinstance(data, list):
        raise StoreError(f"the store did not return a list of {model.__name__}")
    return [_parse(model, item) for item in data]


def _product_path(product_id: str) -> str:
    # IDs can originate from model output: refuse anything that could change the URL's meaning.
    if not re.fullmatch(PRODUCT_ID_PATTERN, product_id):
        raise StoreError(f"invalid product id {product_id!r}", status=422)
    return f"/products/{product_id}"


def _drop_none(**params: str | None) -> dict[str, str]:
    return {key: value for key, value in params.items() if value is not None}


def _error_detail(response: httpx2.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except (ValueError, AttributeError):
        return response.text[:200]
