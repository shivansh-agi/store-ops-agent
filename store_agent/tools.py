"""The single registry of everything the model can ask for, with typed inputs.

``kind`` drives the policy: read and control calls are allowed, write calls are asked or blocked.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from store_agent.analysis import AnalysisDB
from store_agent.models import ChangeKind, Finding
from store_agent.store import PRODUCT_ID_PATTERN, StoreReader

MAX_ENTERED = 1_000_000  # refuses absurd numbers before any arithmetic is done on them

# The values a write can carry. A reviewer's edit is validated against the same types.
Price = Annotated[
    float,
    Field(
        strict=True, allow_inf_nan=False, le=MAX_ENTERED, description="In USD, at most 2 decimals."
    ),
]
NewStatus = Literal["active", "hidden"]
Quantity = Annotated[int, Field(strict=True, le=MAX_ENTERED, description="Units to order.")]


class ToolKind(StrEnum):
    READ = "read"
    WRITE = "write"
    CONTROL = "control"


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunSql(_Args):
    query: str = Field(description="One SQLite SELECT. Name every column with AS.")


class GetProduct(_Args):
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)


class _Proposal(_Args):
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    reason: str = Field(
        pattern=r"\S", description="Why. Cite figures as placeholders such as {q2.price}."
    )
    evidence: list[str] = Field(min_length=1, description="Refs of supporting tool results.")


class ProposePriceChange(_Proposal):
    new_price: Price


class ProposeStatusChange(_Proposal):
    status: NewStatus


class ProposeRestockOrder(_Proposal):
    quantity: Quantity


class SubmitReport(_Args):
    summary: str = Field(description="What happened and what you propose. No typed figures.")
    findings: list[Finding]


Rows = list[dict[str, Any]]
ReadHandler = Callable[[AnalysisDB, StoreReader, Any], tuple[Rows, bool]]  # (rows, truncated)


def _run_sql(db: AnalysisDB, _: StoreReader, args: RunSql) -> tuple[Rows, bool]:
    result = db.query(args.query)
    return [dict(zip(result.columns, row, strict=True)) for row in result.rows], result.truncated


def _get_product(_: AnalysisDB, store: StoreReader, args: GetProduct) -> tuple[Rows, bool]:
    return [store.product(args.product_id).model_dump()], False


@dataclass(frozen=True)
class Tool:
    name: str
    kind: ToolKind
    args: type[BaseModel]
    description: str
    change: ChangeKind | None = None  # set for write tools
    read: ReadHandler | None = None  # set for read tools


_QUEUES = "This does not change the store: it queues the change for a human reviewer."

TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "run_sql",
            ToolKind.READ,
            RunSql,
            "Query the store snapshot. Use it for every computation. Returns rows with a ref.",
            read=_run_sql,
        ),
        Tool(
            "get_product",
            ToolKind.READ,
            GetProduct,
            "Read one product's live state (price, cost, stock, status). Returns a ref.",
            read=_get_product,
        ),
        Tool(
            "propose_price_change",
            ToolKind.WRITE,
            ProposePriceChange,
            f"Propose a new price. {_QUEUES}",
            ChangeKind.PRICE,
        ),
        Tool(
            "propose_status_change",
            ToolKind.WRITE,
            ProposeStatusChange,
            f"Propose showing or hiding a product. {_QUEUES}",
            ChangeKind.STATUS,
        ),
        Tool(
            "propose_restock_order",
            ToolKind.WRITE,
            ProposeRestockOrder,
            f"Propose a restock order. {_QUEUES}",
            ChangeKind.RESTOCK,
        ),
        Tool(
            "submit_report",
            ToolKind.CONTROL,
            SubmitReport,
            "Finish: submit your diagnosis. Call it alone, after seeing all proposal results.",
        ),
    )
}


def tool_definitions() -> list[dict[str, Any]]:
    """Provider-neutral definitions; the LLM adapter adapts the schema to its API."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.args.model_json_schema()}
        for t in TOOLS.values()
    ]
