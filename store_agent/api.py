"""HTTP API. Deliberately thin: decisions live in the service, the policy and the executor."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from store_agent.models import (
    Proposal,
    ProposalState,
    ReviewRequest,
    Run,
    RunStatus,
    Text,
)
from store_agent.report import build_report, cited_evidence, diagnosis_refs, evidence_view
from store_agent.service import (
    FINISHED,
    AgentService,
    ConflictError,
    InvalidReviewError,
    NotFoundError,
)


class StartRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: Text = Field(min_length=1, max_length=4_000)


def create_app(service: AgentService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.recover()
        yield
        service.close()

    app = FastAPI(title="Store Ops Agent", version="0.1.0", lifespan=lifespan)
    _register_errors(app)

    @app.post("/runs", status_code=202)
    def start_run(body: StartRun) -> dict[str, str]:
        run = service.start(body.request)
        return {"run_id": run.id, "status": run.status}

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return run_view(service.get(run_id))

    @app.get("/runs/{run_id}/events")
    def get_events(run_id: str) -> list[dict[str, Any]]:
        service.get(run_id)
        return service.db.events(run_id)

    @app.post("/runs/{run_id}/review")
    def review_run(run_id: str, body: ReviewRequest) -> dict[str, Any]:
        return run_view(service.review(run_id, body))

    @app.get("/runs/{run_id}/report")
    def get_report(run_id: str) -> dict[str, Any]:
        run = service.get(run_id)
        if run.status not in FINISHED:
            raise ConflictError(f"run is {run.status}; the report is available once it ends")
        return build_report(run)

    return app


def _register_errors(app: FastAPI) -> None:
    @app.exception_handler(NotFoundError)
    def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ConflictError)
    def conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(RequestValidationError)
    def unprocessable(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default echoes the input, and a NaN or a lone surrogate then fails to encode.
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        printable = [problem.encode(errors="replace").decode() for problem in problems]
        return JSONResponse({"detail": printable}, status_code=422)

    @app.exception_handler(InvalidReviewError)
    def invalid(_: Request, exc: InvalidReviewError) -> JSONResponse:
        return JSONResponse({"detail": exc.problems}, status_code=422)


def run_view(run: Run) -> dict[str, Any]:
    """What a reviewer needs: the diagnosis, each pending change with its evidence, and status."""
    decided = [p for p in run.proposals if p.state != ProposalState.PENDING]
    refs = [*diagnosis_refs(run), *(ref for p in decided for ref in p.evidence)]
    return {
        "run_id": run.id,
        "request": run.request,
        "status": run.status,
        "stage": _stage(run),
        "review_round": run.review_round,
        "created_at": run.created_at,
        "pending_changes": [_pending_view(run, p) for p in run.pending()],
        "decided_changes": [
            p.model_dump(exclude={"review_round", "daily_orders"}) for p in decided
        ],
        "blocked_by_policy": [b.model_dump() for b in run.blocked],
        "diagnosis": {
            "summary": run.summary,
            "findings": [f.model_dump() for f in run.findings],
            "withheld": run.withheld,
            "evidence": cited_evidence(run, refs),
        },
        "error": run.error,
    }


def _stage(run: Run) -> str:
    if run.status == RunStatus.RUNNING:
        return "investigating" if run.review_round == 0 else "revising"
    if run.status in FINISHED:
        return "finished"
    return str(run.status)


def _pending_view(run: Run, proposal: Proposal) -> dict[str, Any]:
    view = proposal.model_dump(
        include={"id", "kind", "product_id", "current", "value", "reason", "impact"}
    )
    view["evidence"] = [
        evidence_view(run.evidence[ref]) for ref in proposal.evidence if ref in run.evidence
    ]
    return view
