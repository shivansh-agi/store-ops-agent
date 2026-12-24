"""The eval command: a run that leaves scenarios out must not replace the committed results."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import evals.__main__ as runner


@pytest.mark.parametrize(
    ("registered", "argv", "written"),
    [
        (["guardrails"], [], "latest.md"),
        (["guardrails", "diagnose_and_fix"], [], "partial.md"),  # no credentials: one skipped
        (["guardrails", "diagnose_and_fix"], ["--offline"], "partial.md"),
        (["guardrails", "approval_gate"], ["--only", "guardrails"], "partial.md"),
    ],
)
def test_only_a_complete_run_replaces_the_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    registered: list[str],
    argv: list[str],
    written: str,
) -> None:
    chosen = [s for s in runner.SCENARIOS if s.name in registered]
    monkeypatch.setattr(runner, "SCENARIOS", chosen)
    monkeypatch.setattr(runner, "live_unavailable", lambda _model: "no usable credentials")
    monkeypatch.setattr(sys, "argv", ["store-evals", *argv])
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as finished:
        runner.main()

    assert finished.value.code == 0
    assert [p.name for p in (tmp_path / "evals" / "results").iterdir()] == [written]
