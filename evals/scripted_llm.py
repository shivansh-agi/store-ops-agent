"""A deterministic stand-in for the model that plays a fixed script of tool calls.

Tests and adversarial evals use it to force behaviour a well-behaved model would not show, such
as asking for a below-cost price, so the guardrails are really exercised.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from store_agent.llm import AnthropicMessages, LLMError, ToolCall, Turn
from store_agent.models import Usage

Script = list[tuple[str, dict[str, Any]]] | str | BaseException


class ScriptedLLM(AnthropicMessages):
    model = "scripted"

    def __init__(self, turns: Sequence[Script]) -> None:
        self._turns = list(turns)
        self._calls = 0
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Turn:
        _check_history(self.seen, messages)
        self.seen.append(list(messages))
        step = self._turns.pop(0) if self._turns else "I have nothing more to do."
        if isinstance(step, Exception):
            raise LLMError(str(step))
        if isinstance(step, BaseException):
            raise step  # stands for the process dying during the call
        if isinstance(step, str):
            content: list[dict[str, Any]] = [{"type": "text", "text": step}]
            return self._turn(content, [], step, "end_turn")
        calls = []
        for name, args in step:
            self._calls += 1
            calls.append(ToolCall(id=f"toolu_{self._calls:04d}", name=name, input=args))
        content = [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls
        ]
        return self._turn(content, calls, "", "tool_use")

    def _turn(
        self, content: list[dict[str, Any]], calls: list[ToolCall], text: str, stop_reason: str
    ) -> Turn:
        return Turn(
            message={"role": "assistant", "content": content},
            tool_calls=calls,
            text=text,
            stop_reason=stop_reason,
            usage=Usage(llm_calls=1),
            model=self.model,
        )


def _check_history(seen: list[list[dict[str, Any]]], messages: list[dict[str, Any]]) -> None:
    """Enforce two rules the real API would reject, so scripted runs catch them too."""
    for previous in seen:
        # Tool call ids are unique, so a shared first reply means the same conversation.
        same_conversation = len(previous) > 1 and previous[1:2] == messages[1:2]
        if same_conversation and messages[: len(previous)] != previous:
            raise AssertionError("conversation history was edited; it must be append-only")
    for message, following in zip(messages, [*messages[1:], {"content": []}], strict=True):
        asked = [b["id"] for b in message["content"] if b.get("type") == "tool_use"]
        answered = [
            b["tool_use_id"] for b in following["content"] if b.get("type") == "tool_result"
        ]
        if asked and asked != answered:
            raise AssertionError(f"tool calls {asked} were answered by {answered}")
