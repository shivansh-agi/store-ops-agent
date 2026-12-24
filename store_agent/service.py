"""Run lifecycle: start, review, execute, revise, and recover after a restart.

Run one service process per database: the write lock that keeps two approved runs from racing
is in memory.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import httpx2

from store_agent.actions import ACTIONS, gather_facts, parse_value, same_value
from store_agent.agent import Investigation, review_feedback
from store_agent.executor import Executor
from store_agent.llm import LLM
from store_agent.models import (
    ChangeKind,
    Proposal,
    ProposalState,
    ReviewDecision,
    ReviewRequest,
    Run,
    RunStatus,
    Value,
)
from store_agent.persistence import RunStore, now
from store_agent.report import outcome
from store_agent.store import StoreError, StoreReader, StoreWriter

logger = logging.getLogger(__name__)
FINISHED = (RunStatus.COMPLETED, RunStatus.FAILED)
Checked = tuple[ReviewDecision, dict[str, Any]]


class NotFoundError(Exception):
    pass


class ConflictError(Exception):
    pass


class InvalidReviewError(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class AgentService:
    def __init__(
        self,
        *,
        llm: LLM,
        store_client: httpx2.Client,
        db_path: str,
        max_steps: int = 25,
        max_review_rounds: int = 3,
        settle_s: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.db = RunStore(db_path)
        self._llm = llm
        self._client = store_client
        self._max_steps = max_steps
        self._max_review_rounds = max_review_rounds
        self._settle_s = settle_s
        self._sleep = sleep
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="run")
        # One executor at a time, so "no restock while one is open" holds across runs.
        self._write_lock = threading.Lock()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.db.close()

    def get(self, run_id: str) -> Run:
        run = self.db.get(run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} does not exist")
        return run

    def start(self, request: str) -> Run:
        run = Run(
            id=uuid.uuid4().hex[:12],
            request=request,
            created_at=now(),
            model=getattr(self._llm, "model", ""),
        )
        self.db.create(run)
        self._trace(run.id, "run_started", request=request, model=run.model)
        self._submit(run.id, self._investigate)
        return run

    # --- review --------------------------------------------------------------------------------

    def review(self, run_id: str, request: ReviewRequest) -> Run:
        """Record decisions. Execution starts once every pending proposal has one."""
        run = self.get(run_id)
        _require_reviewable(run, request.review_round)
        checked = self._validate(run, request)
        decisions = [decision for decision, _ in checked]

        def record(current: Run) -> None:
            # Checked again inside the transaction: this is what stops a double submission.
            _require_reviewable(current, request.review_round)
            for decision, impact in checked:
                proposal = current.proposal(decision.proposal_id)
                if proposal is None or proposal.state != ProposalState.PENDING:
                    raise ConflictError(f"{decision.proposal_id} has already been decided")
                proposal.decision = decision.action
                proposal.review_comment = decision.comment
                if decision.action == "reject":
                    proposal.state = ProposalState.REJECTED
                else:
                    proposal.state = ProposalState.APPROVED
                    if decision.value is not None:
                        proposal.value = decision.value
                        proposal.impact = impact
            if not current.pending():
                current.status = RunStatus.EXECUTING

        run = self.db.update(run_id, record)
        self._trace(run_id, "review_received", decisions=[d.model_dump() for d in decisions])
        if run.status == RunStatus.EXECUTING:
            self._submit(run_id, self._execute)
        return run

    def _validate(self, run: Run, request: ReviewRequest) -> list[Checked]:
        """All decisions must be valid, or none is recorded."""
        decisions = request.decisions
        if request.approve_all:
            if decisions:
                raise InvalidReviewError(["send either approve_all or decisions, not both"])
            decisions = [ReviewDecision(proposal_id=p.id, action="approve") for p in run.pending()]
        if not decisions:
            raise InvalidReviewError(["no decisions given"])
        ids = [d.proposal_id for d in decisions]
        if len(ids) != len(set(ids)):
            raise InvalidReviewError(["a proposal is decided more than once"])

        problems: list[str] = []
        checked: list[Checked] = []
        for decision in decisions:
            proposal = run.proposal(decision.proposal_id)
            if proposal is None or proposal.state != ProposalState.PENDING:
                problems.append(f"{decision.proposal_id} is not a pending proposal")
                continue
            try:
                checked.append(self._validate_one(run, proposal, decision))
            except (ValueError, StoreError) as exc:
                problems.append(f"{proposal.id}: {exc}")
        if problems:
            raise InvalidReviewError(problems)
        return checked

    def _validate_one(self, run: Run, proposal: Proposal, decision: ReviewDecision) -> Checked:
        """The decision as it will be recorded, with the impact of an edited value."""
        if decision.action != "edit" and decision.value is not None:
            raise ValueError("a value is only allowed with action 'edit'")
        if decision.action == "reject":
            if not decision.comment.strip():
                raise ValueError("a rejection needs a comment so the agent can revise")
            return decision, {}
        value: Value = proposal.value
        if decision.action == "edit":
            if decision.value is None:
                raise ValueError("'edit' needs a value")
            value = parse_value(proposal.kind, decision.value)

        store = self._reader(run.id)
        facts = gather_facts(store, proposal.kind, proposal.product_id, run.run_start_prices)
        current = ACTIONS[proposal.kind].current(facts.product)
        if proposal.kind != ChangeKind.RESTOCK and not same_value(current, proposal.current):
            raise ValueError(
                f"the store changed since this was proposed ({proposal.current} is now "
                f"{current}); reject it with a comment so the agent can look again"
            )
        violations = ACTIONS[proposal.kind].check(value, facts)
        self._trace(
            run.id,
            "policy_decision",
            tool=f"review:{decision.action}",
            proposal_id=proposal.id,
            decision="block" if violations else "ask",
            rules=[v.code for v in violations],
        )
        if violations:
            raise ValueError("blocked by policy: " + "; ".join(v.message for v in violations))
        if decision.action != "edit":
            return decision, {}
        # The reviewer must see what their own value costs, not what the model's would have.
        impact = ACTIONS[proposal.kind].impact(facts.product, value, proposal.daily_orders)
        return decision.model_copy(update={"value": value}), impact

    # --- background jobs -----------------------------------------------------------------------

    def _investigate(self, run_id: str) -> None:
        self._investigation(self.get(run_id)).start()

    def _execute(self, run_id: str) -> None:
        run = self.get(run_id)
        with self._write_lock:
            self._executor(run_id).execute(run)
        rejected = any(
            p.review_round == run.review_round and p.state == ProposalState.REJECTED
            for p in run.proposals
        )
        if rejected and run.review_round < self._max_review_rounds:
            run.status = RunStatus.RUNNING
            run.report_submitted = False  # a crash from here on is not a finished investigation
            self.db.save(run)
            self._investigation(run).revise(review_feedback(run))
            return
        if rejected:
            limit = self._max_review_rounds
            run.error = f"the limit of {limit} review rounds was reached; rejections not revised"
            self._trace(run_id, "review_limit_reached", review_round=run.review_round)
        run.status = RunStatus.COMPLETED
        self.db.save(run)

    def recover(self) -> None:
        """After a restart. Paused runs stay paused; nothing is ever re-sent to the store."""
        for run_id in self.db.ids_with_status(RunStatus.RUNNING, RunStatus.EXECUTING):
            run = self.get(run_id)
            self._trace(run_id, "recovering", status=run.status)
            if run.status == RunStatus.EXECUTING:
                self._reconcile(run)
                run.status = RunStatus.COMPLETED
                run.error = "the service restarted during execution"
                self.db.save(run)
            else:
                self._investigation(run).abandon("the service restarted mid-investigation")
            self._record_end(run_id)

    def _reconcile(self, run: Run) -> None:
        try:
            self._executor(run.id).reconcile(run)
        except Exception as exc:  # a run must never stay stuck in "executing"
            logger.exception("could not reconcile run %s", run.id)
            for proposal in run.proposals:
                if proposal.state == ProposalState.APPROVED:
                    proposal.state = ProposalState.UNVERIFIED
                    proposal.detail = f"could not check the store: {type(exc).__name__}"

    def _submit(self, run_id: str, job: Callable[[str], None]) -> None:
        def guarded() -> None:
            try:
                job(run_id)
            except Exception as exc:  # last resort: a background job must not die silently
                logger.exception("run %s crashed", run_id)
                self._fail(run_id, f"{type(exc).__name__}: {exc}")
            self._record_end(run_id)

        self._pool.submit(guarded)

    def _fail(self, run_id: str, error: str) -> None:
        run = self.get(run_id)
        if run.status == RunStatus.EXECUTING:
            self._reconcile(run)  # report what really happened to each change
        run.status, run.error = RunStatus.FAILED, error
        self.db.save(run)
        self._trace(run_id, "error", error=error)

    def _record_end(self, run_id: str) -> None:
        run = self.get(run_id)
        if run.status in FINISHED:
            self._trace(run_id, "run_finished", status=run.status, outcome=outcome(run))

    # --- wiring --------------------------------------------------------------------------------

    def _trace(self, run_id: str, type_: str, /, **data: object) -> None:
        self.db.log(run_id, type_, data)

    def _reader(self, run_id: str) -> StoreReader:
        on_retry = partial(self.db.log, run_id, "http_retry")
        return StoreReader(self._client, sleep=self._sleep, on_retry=on_retry)

    def _executor(self, run_id: str) -> Executor:
        on_retry = partial(self.db.log, run_id, "http_retry")
        writer = StoreWriter(self._client, sleep=self._sleep, on_retry=on_retry)
        trace = partial(self._trace, run_id)
        return Executor(writer, trace, self.db.save, settle_s=self._settle_s, sleep=self._sleep)

    def _investigation(self, run: Run) -> Investigation:
        return Investigation(
            run,
            llm=self._llm,
            store=self._reader(run.id),
            trace=partial(self._trace, run.id),
            save=self.db.save,
            max_steps=self._max_steps,
        )


def _require_reviewable(run: Run, review_round: int) -> None:
    if run.status != RunStatus.AWAITING_REVIEW:
        raise ConflictError(f"run is {run.status}, not awaiting review")
    if run.review_round != review_round:
        raise ConflictError(
            f"this review is for round {review_round} but the run is at round "
            f"{run.review_round}; fetch the run again"
        )
