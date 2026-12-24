"""LLM provider wiring, isolated from the loop and the policy.

The loop only sees ``LLM``: it gets tool calls back and appends opaque message dicts. Swapping
providers means writing another class with these three methods, whose turns report
``stop_reason`` as "tool_use" or "end_turn" when they completed normally.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic

from store_agent.models import Usage

# Models on which the API can re-run a refused request on a fallback model by itself.
_SERVER_FALLBACK_PREFIXES = (
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-fable",
)


class LLMError(Exception):
    """The model could not be called; the loop ends the run honestly."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ToolOutcome:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Turn:
    message: dict[str, Any] | None  # appended to the history verbatim; None: nothing to keep
    tool_calls: list[ToolCall]
    text: str
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class LLM(Protocol):
    def complete(
        self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Turn: ...

    def user_message(self, text: str) -> dict[str, Any]: ...

    def results_message(self, outcomes: Sequence[ToolOutcome]) -> dict[str, Any]: ...


class AnthropicMessages:
    """Message construction shared with the scripted model used by tests and evals."""

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def results_message(self, outcomes: Sequence[ToolOutcome]) -> dict[str, Any]:
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": o.call_id,
                "content": o.content,
                "is_error": o.is_error,
            }
            for o in outcomes
        ]
        return {"role": "user", "content": blocks}


class AnthropicLLM(AnthropicMessages):
    def __init__(
        self,
        model: str,
        *,
        effort: str = "medium",
        max_tokens: int = 16_000,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._client = client or anthropic.Anthropic(max_retries=4, timeout=180.0)

    def complete(
        self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Turn:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "system": system,
            # strict: the API holds tool inputs to the schema. We still validate every call.
            "tools": [
                {**t, "input_schema": anthropic.transform_schema(t["input_schema"]), "strict": True}
                for t in tools
            ],
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
        }
        if not self.model.startswith("claude-haiku-4"):
            request["output_config"] = {"effort": self._effort}

        try:
            response = self._create(request)
            if response.stop_reason == "schema_enforcement_failed":
                response = self._create(request)  # documented as retryable; its calls never run
        except anthropic.AnthropicError as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        except TypeError as exc:  # how the SDK says that it found no credentials
            if "authentication method" not in str(exc):
                raise
            raise LLMError(
                "no Claude API credentials: run `ant auth login` or set ANTHROPIC_API_KEY"
            ) from exc

        usage = response.usage
        content = [block.to_dict(mode="json") for block in response.content]
        return Turn(
            # An empty assistant message would be rejected on the next request.
            message={"role": "assistant", "content": content} if content else None,
            tool_calls=[
                ToolCall(id=b.id, name=b.name, input=dict(b.input))
                for b in response.content
                if b.type == "tool_use"
            ],
            text="".join(b.text for b in response.content if b.type == "text"),
            stop_reason=response.stop_reason or "",
            usage=Usage(
                llm_calls=1,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            model=response.model,
        )

    def _create(self, request: dict[str, Any]) -> Any:
        if self.model.startswith(_SERVER_FALLBACK_PREFIXES):
            return self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
            )
        return self._client.messages.create(**request)
