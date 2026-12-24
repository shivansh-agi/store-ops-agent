"""Domain models for a run. A ``Run`` is the whole durable state, stored as one JSON document."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
)

Value = int | float | str
"""New price (float), new status (str) or restock quantity (int)."""

STORE_WIDE = "store"  # a finding about the whole store rather than one product
UNRECOGNISED = "[unrecognised id]"  # a refused write that named no product we can identify


def _encodable(text: str) -> str:
    text.encode()  # a lone surrogate can be neither stored nor sent back
    return text


Text = Annotated[str, AfterValidator(_encodable)]
"""Free text from an API client."""


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChangeKind(StrEnum):
    PRICE = "price"
    STATUS = "status"
    RESTOCK = "restock"


class ProposalState(StrEnum):
    PENDING = "pending"  # waiting for the reviewer
    APPROVED = "approved"  # approved, not yet executed
    REJECTED = "rejected"
    SUPERSEDED = "superseded"  # replaced by a later proposal for the same target
    VERIFIED = "verified"  # read-back shows the requested value
    FAILED = "failed"  # not applied
    UNVERIFIED = "unverified"  # sent, but the outcome could not be confirmed


class Proposal(BaseModel):
    id: str
    kind: ChangeKind
    product_id: str
    current: Value  # in the store when proposed (stock level for a restock)
    proposed_value: Value  # what the model asked for
    value: Value  # what will be written; differs only if the reviewer edited it
    reason: str
    evidence: list[str]
    impact: dict[str, Any] = Field(default_factory=dict)  # computed by code for the reviewer
    daily_orders: float = 0.0  # unrounded recent sales rate, to recompute the impact of an edit
    review_round: int
    state: ProposalState = ProposalState.PENDING
    decision: Literal["approve", "edit", "reject"] | None = None
    review_comment: str = ""
    observed: Value | None = None  # read back from the store after writing
    attempts: int = 0
    detail: str = ""


class Evidence(BaseModel):
    """One read-tool result. The model cites its cells; it never retypes numbers."""

    ref: str
    tool: str
    input: dict[str, Any]
    rows: list[dict[str, Any]]
    truncated: bool = False


def in_ref_order(refs: Iterable[str]) -> list[str]:
    """Unique evidence refs, q2 before q10."""
    return sorted(set(refs), key=lambda ref: int(ref[1:]))


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(
        description='Product the finding is about, e.g. SKU-003, or "store" for the whole store.'
    )
    issue: Literal["price_increase", "hidden_listing", "stockout_risk", "out_of_stock", "other"]
    explanation: str = Field(
        description="What happened and its impact. Write every figure as a placeholder."
    )
    evidence: list[str] = Field(description="Refs of the tool results that support this.")


class BlockedCall(BaseModel):
    """A write the dispatch layer refused: a policy rule, or anything that stopped it from being
    judged (it fails closed)."""

    kind: ChangeKind
    product_id: str
    value: Value
    violations: list[str]  # rule codes
    message: str
    after: int = 0  # how many proposals existed, which keeps attempts in the order made


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: Usage) -> None:
        for name in type(self).model_fields:
            setattr(self, name, getattr(self, name) + getattr(other, name))


class Run(BaseModel):
    id: str
    request: str
    status: RunStatus = RunStatus.RUNNING
    created_at: str
    model: str = ""
    system_prompt: str = ""
    # Provider-format conversation, append-only and stored verbatim so a resumed run replays the
    # same history. Only the LLM adapter looks inside.
    messages: list[dict[str, Any]] = Field(default_factory=list)
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    proposals: list[Proposal] = Field(default_factory=list)
    blocked: list[BlockedCall] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""
    summary_evidence: list[str] = Field(default_factory=list)  # refs the summary cites
    report_submitted: bool = False
    citation_failures: int = 0
    withheld: list[str] = Field(default_factory=list)  # what was cut from the prose, and why
    run_start_prices: dict[str, float] = Field(default_factory=dict)
    review_round: int = 0
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None

    def pending(self) -> list[Proposal]:
        return [p for p in self.proposals if p.state == ProposalState.PENDING]

    def proposal(self, proposal_id: str) -> Proposal | None:
        return next((p for p in self.proposals if p.id == proposal_id), None)


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: Text
    action: Literal["approve", "edit", "reject"]
    # Strict: a JSON true must not quietly become the quantity 1.
    value: StrictInt | StrictFloat | StrictStr | None = None
    comment: Text = ""


class ReviewRequest(BaseModel):
    """Decisions for some or all pending proposals, or ``approve_all``.

    ``review_round`` ties the decision to what the reviewer actually saw, so a stale or retried
    request can never approve proposals from a later round.
    """

    model_config = ConfigDict(extra="forbid")

    review_round: int
    decisions: list[ReviewDecision] = Field(default_factory=list)
    approve_all: bool = False
