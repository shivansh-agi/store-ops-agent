"""Shared fixtures: the real mock store and the real agent API, with a scripted model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from evals.harness import Session, short_sleep
from evals.scripted_llm import ScriptedLLM


class Harness(Session):
    llm: ScriptedLLM

    def run_script(self, *turns: Any, settle_s: float = 2.0) -> None:
        """Start (or restart) the agent service with a fresh script."""
        self.llm = ScriptedLLM(list(turns))
        self.boot(self.llm, settle_s=settle_s, sleep=short_sleep)


@pytest.fixture
def make_harness(tmp_path: Path) -> Iterator[Any]:
    created: list[Harness] = []

    def make(**faults: object) -> Harness:
        harness = Harness(tmp_path)
        harness.wait_timeout = 10.0  # scripted runs take well under a second: fail fast
        harness.reset(**faults)
        created.append(harness)
        return harness

    yield make
    for harness in created:
        harness.shutdown()
