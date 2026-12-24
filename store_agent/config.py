"""Settings. Each field can be overridden with a ``STORE_AGENT_<NAME>`` environment variable."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class Settings:
    store_url: str = "http://127.0.0.1:8100"
    db_path: str = "data/agent.db"
    port: int = 8000
    model: str = "claude-opus-5-6"
    effort: str = "medium"
    max_steps: int = 25  # model calls per investigation
    max_review_rounds: int = 3
    settle_seconds: float = 10.0  # how long to poll for an eventually consistent change

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        defaults = cls()
        overrides: dict[str, Any] = {}
        for item in fields(cls):
            raw = env.get(f"STORE_AGENT_{item.name.upper()}")
            if raw is not None:
                overrides[item.name] = type(getattr(defaults, item.name))(raw)
        return cls(**overrides)
