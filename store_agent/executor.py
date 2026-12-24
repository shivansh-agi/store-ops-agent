"""Applies approved changes. The only code that is handed a ``StoreWriter``.

Every write goes: fresh read -> precondition and policy re-check -> write -> read back. A change
is reported as VERIFIED only when the store shows the requested value, and a write whose fate is
unknown is never sent again.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from store_agent.actions import ACTIONS, WriteAction, gather_facts, same_value
from store_agent.models import ChangeKind, Proposal, ProposalState, Run, Value
from store_agent.policy import Decision, Violation
from store_agent.store import StoreError, StoreWriter

logger = logging.getLogger(__name__)
Trace = Callable[..., None]
POLL_S = 0.25


class Executor:
    def __init__(
        self,
        store: StoreWriter,
        trace: Trace,
        save: Callable[[Run], None],
        *,
        settle_s: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._store = store
        self._trace = trace
        self._save = save
        self._settle_s = settle_s
        self._sleep = sleep

    def execute(self, run: Run) -> None:
        """Apply every approved change. One failure never stops the others."""
        for proposal in run.proposals:
            if proposal.state != ProposalState.APPROVED:
                continue
            try:
                self._apply(run, proposal)
            except Exception as exc:  # a bug or surprise must not strand the other changes
                logger.exception("change %s of run %s crashed", proposal.id, run.id)
                self._settle(run, proposal, f"an unexpected {type(exc).__name__}")
            self._save(run)

    def reconcile(self, run: Run) -> None:
        """After execution was interrupted: find out what happened by reading only."""
        for proposal in run.proposals:
            if proposal.state == ProposalState.APPROVED:
                self._settle(run, proposal, "execution was interrupted")
        self._save(run)

    def _settle(self, run: Run, proposal: Proposal, why: str) -> None:
        """Decide the state of a change whose execution broke off. Never writes."""
        if proposal.attempts == 0:
            self._finish(proposal, ProposalState.FAILED, f"{why} before anything was sent")
            return
        observed, error = self._read_back(run, proposal, ACTIONS[proposal.kind])
        if error:
            detail = f"{why} and the store could not be read: {error}"
            self._finish(proposal, ProposalState.UNVERIFIED, detail)
        elif same_value(observed, proposal.value):
            detail = f"confirmed by read-back after {why}; nothing was re-sent"
            self._finish(proposal, ProposalState.VERIFIED, detail, observed)
        else:
            detail = f"{why}; nothing was re-sent, please check the store"
            self._finish(proposal, ProposalState.UNVERIFIED, detail, observed)

    def _apply(self, run: Run, proposal: Proposal) -> None:
        action = ACTIONS[proposal.kind]
        key = _key(run, proposal)
        before = None
        try:
            before = action.observe(self._store, proposal.product_id, key)
            if same_value(before, proposal.value):
                detail = "store already showed this value; nothing was written"
                self._finish(proposal, ProposalState.VERIFIED, detail, before)
                return
            problem = self._recheck(run, proposal, action)
        except StoreError as exc:
            problem = f"could not read the store before writing: {exc}"
        if problem:
            self._finish(proposal, ProposalState.FAILED, f"{problem}; nothing was written", before)
            return
        self._write_and_verify(run, proposal, action, before)

    def _recheck(self, run: Run, proposal: Proposal, action: WriteAction) -> str | None:
        """Judge the change again against the store as it is now, not as it was at review time."""
        facts = gather_facts(self._store, proposal.kind, proposal.product_id, run.run_start_prices)
        current = action.current(facts.product)
        violations = action.check(proposal.value, facts)
        # Stock moves with sales, so it is not a precondition for a restock.
        if proposal.kind != ChangeKind.RESTOCK and not same_value(current, proposal.current):
            message = f"the store changed since review: {proposal.current} is now {current}"
            violations.insert(0, Violation("stale_value", message))
        self._trace(
            "policy_decision",
            tool="execute",
            proposal_id=proposal.id,
            decision=Decision.BLOCK if violations else Decision.ALLOW,
            rules=[v.code for v in violations],
        )
        if violations:
            return "blocked at execution: " + "; ".join(v.message for v in violations)
        return None

    def _write_and_verify(
        self, run: Run, proposal: Proposal, action: WriteAction, before: Value | None
    ) -> None:
        reason = f"{proposal.reason} {_key(run, proposal)}"
        observed = before
        for attempt in range(1, action.attempts + 1):
            proposal.attempts = attempt
            self._save(run)  # record the attempt before sending, for crash recovery
            self._trace(
                "write_attempt",
                proposal_id=proposal.id,
                attempt=attempt,
                product_id=proposal.product_id,
                value=proposal.value,
            )
            send_error = None
            try:
                action.apply(self._store, proposal.product_id, proposal.value, reason)
            except StoreError as exc:
                if not exc.maybe_applied:
                    detail = f"the store rejected the write: {exc}"
                    self._finish(proposal, ProposalState.FAILED, detail, before)
                    return
                send_error = exc

            observed, read_error = self._read_back(run, proposal, action)
            if read_error:
                detail = f"could not read back the result: {read_error}; please check the store"
                self._finish(proposal, ProposalState.UNVERIFIED, detail)
                return
            if same_value(observed, proposal.value):
                detail = f"read-back matches after {attempt} attempt(s)"
                self._finish(proposal, ProposalState.VERIFIED, detail, observed)
                return
            if send_error:
                detail = f"outcome unknown ({send_error}); not re-sent"
                self._finish(proposal, ProposalState.UNVERIFIED, detail, observed)
                return
            if not same_value(observed, before):
                detail = "the store shows a value nobody asked for; not retrying"
                self._finish(proposal, ProposalState.FAILED, detail, observed)
                return

        if action.eventually_consistent:
            detail = f"accepted but still not visible after {self._settle_s:g}s; it may yet apply"
            self._finish(proposal, ProposalState.UNVERIFIED, detail, observed)
            return
        detail = f"accepted by the store {action.attempts} time(s) but reading back never showed it"
        self._finish(proposal, ProposalState.FAILED, detail, observed)

    def _read_back(
        self, run: Run, proposal: Proposal, action: WriteAction
    ) -> tuple[Value | None, str | None]:
        """Read the object back, polling while an eventually consistent change settles."""
        settle = self._settle_s if action.eventually_consistent else 0.0
        deadline = time.monotonic() + settle
        while True:
            observed, error = None, None
            try:
                observed = action.observe(self._store, proposal.product_id, _key(run, proposal))
            except StoreError as exc:
                error = str(exc)
            matches = error is None and same_value(observed, proposal.value)
            self._trace(
                "read_back",
                proposal_id=proposal.id,
                observed=observed,
                matches=matches,
                error=error,
            )
            if matches or time.monotonic() >= deadline:
                return observed, error
            self._sleep(POLL_S)

    def _finish(
        self,
        proposal: Proposal,
        state: ProposalState,
        detail: str,
        observed: Value | None = None,
    ) -> None:
        proposal.state, proposal.detail, proposal.observed = state, detail, observed
        outcome: dict[str, Any] = {"state": state, "detail": detail, "observed": observed}
        self._trace("write_outcome", proposal_id=proposal.id, **outcome)


def _key(run: Run, proposal: Proposal) -> str:
    """Tag written into the store's audit note / order reason, unique per change."""
    return f"[{run.id}:{proposal.id}]"
