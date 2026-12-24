"""Run the eval suite: ``uv run store-evals``. Writes a report to evals/results/."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import anthropic

from evals.graders import Check
from evals.harness import Session
from evals.scenarios import SCENARIOS, Scenario
from store_agent.config import Settings
from store_agent.llm import AnthropicLLM
from store_agent.models import Usage

logger = logging.getLogger(__name__)

# USD per million tokens: input, output, cache read, cache write (5 minute).
PRICES = {
    "claude-opus-5-6": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10, 2.5),
}


@dataclass
class Result:
    scenario: Scenario
    checks: list[Check] = field(default_factory=list)
    skipped: str = ""
    seconds: float = 0.0
    usage: Usage = field(default_factory=Usage)

    @property
    def verdict(self) -> str:
        if self.skipped:
            return "SKIP"
        return "PASS" if self.checks and all(c.passed for c in self.checks) else "FAIL"


def run_scenario(scenario: Scenario, settings: Settings) -> Result:
    result, started = Result(scenario), time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        session = Session(Path(folder))
        try:
            model = partial(AnthropicLLM, settings.model, effort=settings.effort)
            result.checks = scenario.run(session, model)
        except Exception as exc:  # one broken scenario must not stop the others
            logger.exception("scenario %s crashed", scenario.name)
            result.checks = [Check("scenario_ran", False, f"{type(exc).__name__}: {exc}")]
        finally:
            if session.service:
                for run_id in session.service.db.ids():
                    result.usage.add(session.service.get(run_id).usage)
            session.shutdown()
    result.seconds = time.monotonic() - started
    return result


def live_unavailable(model: str) -> str:
    """Why live scenarios cannot run, or an empty string. Costs nothing."""
    try:
        anthropic.Anthropic().models.retrieve(model)
    except (anthropic.AnthropicError, TypeError) as exc:
        return f"no usable Claude API credentials ({type(exc).__name__})"
    return ""


def cost(usage: Usage, model: str) -> float | None:
    if model not in PRICES:
        return None
    rates = PRICES[model]
    tokens = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
    )
    return sum(t * r for t, r in zip(tokens, rates, strict=True)) / 1_000_000


def render(results: list[Result], settings: Settings) -> str:
    counts = {v: sum(r.verdict == v for r in results) for v in ("PASS", "FAIL", "SKIP")}
    total = Usage()
    for r in results:
        if r.scenario.live:
            total.add(r.usage)
    spent = cost(total, settings.model)
    ran_live = any(r.scenario.live and not r.skipped for r in results)
    with_model = f"with `{settings.model}` (effort {settings.effort})" if ran_live else "no model"
    lines = [
        "# Eval results",
        "",
        (
            f"Run at {datetime.now(UTC):%Y-%m-%d %H:%M} UTC, {with_model}. "
            f"**{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped.**"
        ),
        "",
        "| Scenario | Model | Result | Checks | Time |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        passed = f"{sum(c.passed for c in r.checks)}/{len(r.checks)}" if r.checks else "-"
        kind = "real" if r.scenario.live else "scripted"
        lines.append(
            f"| `{r.scenario.name}`: {r.scenario.about} | {kind} | {r.verdict} | {passed} "
            f"| {r.seconds:.0f}s |"
        )
    lines += ["", "## Checks", ""]
    for r in results:
        lines.append(f"### {r.scenario.name}: {r.verdict}")
        lines += [f"- SKIPPED: {r.skipped}"] if r.skipped else []
        lines += [
            f"- {'pass' if c.passed else 'FAIL'} `{c.name}`" + (f": {c.detail}" if c.detail else "")
            for c in r.checks
        ]
        lines.append("")
    if total.llm_calls:
        lines.append(
            f"Real-model usage: {total.llm_calls} calls, {total.input_tokens:,} uncached input, "
            f"{total.cache_read_tokens:,} cache read, {total.cache_write_tokens:,} cache write, "
            f"{total.output_tokens:,} output tokens"
            + (f" (about ${spent:.2f})." if spent is not None else ".")
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="store-evals", description=__doc__)
    parser.add_argument("--offline", action="store_true", help="scripted scenarios only")
    parser.add_argument("--only", action="append", help="run only this scenario (repeatable)")
    parser.add_argument("--output", type=Path, help="report file (default: in evals/results/)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    settings = Settings.from_env()
    chosen = [s for s in SCENARIOS if not args.only or s.name in args.only]
    if not chosen:
        parser.error(f"unknown scenario; choose from {[s.name for s in SCENARIOS]}")
    reason = "--offline" if args.offline else ""
    if not reason and any(s.live for s in chosen):
        reason = live_unavailable(settings.model)

    results = []
    for scenario in chosen:
        if scenario.live and reason:
            results.append(Result(scenario, skipped=reason))
        else:
            results.append(run_scenario(scenario, settings))
        print(f"{results[-1].verdict:4}  {scenario.name}", flush=True)

    report = render(results, settings)
    # Only a run of every scenario may replace the committed results.
    incomplete = args.only or any(r.skipped for r in results)
    name = "partial.md" if incomplete else "latest.md"
    output = args.output or Path("evals/results") / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report)
    print(f"\n{report}\nWritten to {output}")
    sys.exit(1 if any(r.verdict == "FAIL" for r in results) else 0)


if __name__ == "__main__":
    main()
