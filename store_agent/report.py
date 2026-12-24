"""The final report, assembled by code from read-back results. The model cannot alter an outcome."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from store_agent.models import (
    STORE_WIDE,
    UNRECOGNISED,
    ChangeKind,
    Evidence,
    ProposalState,
    Run,
    Value,
    in_ref_order,
)

NOT_APPLIED_BY_DESIGN = "no_change"  # blocked only because the store already is that way
BLOCKED = "blocked"
NEVER_SENT = (BLOCKED, ProposalState.REJECTED)


def attempted_changes(run: Run) -> list[tuple[ChangeKind, str, str]]:
    """``(kind, product_id, state)`` for every change that still counts towards the outcome.

    Attempts are taken in the order the agent made them. A later one on the same target replaces
    an earlier one only if it was verified, or if the earlier one never reached the store
    (rejected or blocked, then revised). So a rejected, refused or failed follow-up can never
    hide a write that happened, or one that failed.
    """
    attempts = [
        ((b.after, 0), b.kind, b.product_id, BLOCKED, b.value)
        for b in run.blocked
        if NOT_APPLIED_BY_DESIGN not in b.violations
    ]
    attempts += [
        ((index, 1), p.kind, p.product_id, str(p.state), p.value)
        for index, p in enumerate(run.proposals)
        if p.state != ProposalState.SUPERSEDED
    ]
    targets: dict[tuple[ChangeKind, str], list[str]] = {}
    in_place: dict[tuple[ChangeKind, str], Value] = {}  # the last value verified per target
    for _, kind, product_id, state, value in sorted(attempts, key=lambda attempt: attempt[0]):
        # Asking again for what is already in place is not a change that was missed.
        if state == BLOCKED and in_place.get((kind, product_id)) == value:
            continue
        counted = targets.setdefault((kind, product_id), [])
        if state == ProposalState.VERIFIED:
            counted.clear()
            in_place[(kind, product_id)] = value
        elif product_id != UNRECOGNISED:  # nothing says two of these were the same change
            counted[:] = [earlier for earlier in counted if earlier not in NEVER_SENT]
        counted.append(state)
    return [(kind, pid, state) for (kind, pid), states in targets.items() for state in states]


def outcome(run: Run) -> str:
    """ "success" only if every change the agent tried to make is verified in the store and the
    investigation ran to its end."""
    states = {state for _, _, state in attempted_changes(run)}
    if not states:
        return "error" if run.error else "no_changes"
    if states == {ProposalState.VERIFIED}:
        return "success" if run.report_submitted else "incomplete"
    if ProposalState.VERIFIED in states:
        return "partial"
    if states <= set(NEVER_SENT):
        return "rejected" if ProposalState.REJECTED in states else BLOCKED
    return "failed"


def headline(run: Run) -> str:
    changes = attempted_changes(run)
    if not changes:
        return "No changes were attempted." if not run.error else f"The run failed: {run.error}."
    verified = [(kind, pid) for kind, pid, state in changes if state == ProposalState.VERIFIED]
    sentences = [f"{len(verified)} of {len(changes)} attempted changes applied and verified."]
    missed = [
        # "follow-up": another change to the same target did go through, so say which did not.
        f"{kind} {product_id} ({'follow-up ' if (kind, product_id) in verified else ''}{state})"
        for kind, product_id, state in changes
        if state not in (ProposalState.VERIFIED, ProposalState.UNVERIFIED)
    ]
    if missed:
        sentences.append(f"NOT applied: {', '.join(missed)}.")
    unknown = [
        f"{kind} {product_id}"
        for kind, product_id, state in changes
        if state == ProposalState.UNVERIFIED
    ]
    if unknown:
        sentences.append(f"Outcome unknown, check the store: {', '.join(unknown)}.")
    if not run.report_submitted:
        sentences.append("The investigation did not finish, so other problems may remain.")
    return " ".join(sentences)


def findings_without_change(run: Run) -> list[str]:
    """Diagnosed products for which nothing was verified as changed (some may need nothing)."""
    fixed = {p.product_id for p in run.proposals if p.state == ProposalState.VERIFIED}
    return sorted({f.product_id for f in run.findings} - fixed - {STORE_WIDE})


def evidence_view(evidence: Evidence) -> dict[str, Any]:
    return {
        "ref": evidence.ref,
        "tool": evidence.tool,
        "input": evidence.input,
        "row_count": len(evidence.rows),
        "truncated": evidence.truncated,  # the query had more rows than were kept
        "rows": evidence.rows,
    }


def cited_evidence(run: Run, refs: Iterable[str]) -> dict[str, Any]:
    """The queries and rows behind some text, so a reader can check what was cited."""
    return {
        ref: evidence_view(run.evidence[ref]) for ref in in_ref_order(refs) if ref in run.evidence
    }


def diagnosis_refs(run: Run) -> list[str]:
    return [*run.summary_evidence, *(ref for f in run.findings for ref in f.evidence)]


def build_report(run: Run) -> dict[str, Any]:
    changes = [
        p.model_dump(
            include={
                "id",
                "kind",
                "product_id",
                "current",
                "proposed_value",
                "value",
                "decision",
                "review_comment",
                "state",
                "observed",
                "attempts",
                "detail",
                "reason",
                "evidence",
            }
        )
        for p in run.proposals
    ]
    refs = [*diagnosis_refs(run), *(ref for p in run.proposals for ref in p.evidence)]
    return {
        "run_id": run.id,
        "request": run.request,
        "status": run.status,
        "outcome": outcome(run),
        "headline": headline(run),
        "changes": changes,
        "blocked_by_policy": [b.model_dump() for b in run.blocked],
        "diagnosis": {
            "note": "Written by the model. Outcomes above come from reading the store back.",
            "summary": run.summary,
            "findings": [f.model_dump() for f in run.findings],
            "findings_without_a_verified_change": findings_without_change(run),
            "withheld": run.withheld,
        },
        "evidence": cited_evidence(run, refs),
        "model": run.model,
        "usage": run.usage.model_dump(),
        "error": run.error,
    }
