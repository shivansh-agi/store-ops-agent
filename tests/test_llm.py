"""The Claude adapter against a stand-in client: request shape, parsing and failures."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from anthropic.types.beta import BetaMessage

from store_agent.llm import AnthropicLLM, LLMError, ToolOutcome
from store_agent.tools import tool_definitions


def message(content: list[dict[str, Any]], stop_reason: str = "tool_use") -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 10,
            },
        }
    )


CALL = {"type": "tool_use", "id": "toolu_1", "name": "get_product", "input": {"product_id": "S"}}


class FakeClient:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=self.messages)

    def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def complete(llm: AnthropicLLM) -> Any:
    return llm.complete("system", tool_definitions(), [llm.user_message("hello")])


def test_tool_calls_and_usage_are_parsed() -> None:
    client = FakeClient(message([CALL]))
    turn = complete(AnthropicLLM("claude-opus-5-6", client=client))

    [call] = turn.tool_calls
    assert (call.id, call.name, call.input) == ("toolu_1", "get_product", {"product_id": "S"})
    assert turn.stop_reason == "tool_use"
    assert turn.message is not None and turn.message["content"][0]["type"] == "tool_use"
    usage = turn.usage
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (100, 20, 50)


def test_request_uses_strict_tools_explicit_effort_and_refusal_fallbacks() -> None:
    client = FakeClient(message([CALL]))
    complete(AnthropicLLM("claude-opus-5-6", client=client))

    [request] = client.requests
    assert request["system"] == "system"
    assert [t["name"] for t in request["tools"]] == [t["name"] for t in tool_definitions()]
    assert all(tool["strict"] for tool in request["tools"])
    assert all(tool["input_schema"]["additionalProperties"] is False for tool in request["tools"])
    assert request["output_config"] == {"effort": "medium"}
    assert request["fallbacks"] == "default"


def test_schema_enforcement_failure_is_retried_once() -> None:
    broken = message([CALL], stop_reason="schema_enforcement_failed")
    client = FakeClient(broken, message([CALL]))

    turn = complete(AnthropicLLM("claude-opus-5-6", client=client))

    assert turn.stop_reason == "tool_use" and len(client.requests) == 2


def test_api_errors_become_llm_errors() -> None:
    client = FakeClient(anthropic.AnthropicError("overloaded"))

    with pytest.raises(LLMError, match="overloaded"):
        complete(AnthropicLLM("claude-opus-5-6", client=client))


def test_missing_credentials_are_reported_plainly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real SDK with nothing to sign in with, which it reports as a TypeError."""
    for name in [n for n in os.environ if n.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))  # no profile from `ant auth login` either
    client = anthropic.Anthropic(base_url="http://127.0.0.1:9", max_retries=0)
    with pytest.raises(LLMError, match="no Claude API credentials"):
        complete(AnthropicLLM("claude-opus-5-6", client=client))


def test_other_type_errors_are_not_disguised() -> None:
    client = FakeClient(TypeError("unsupported operand"))
    with pytest.raises(TypeError, match="unsupported operand"):
        complete(AnthropicLLM("claude-opus-5-6", client=client))


def test_an_empty_reply_is_not_replayed_in_the_history() -> None:
    client = FakeClient(message([], stop_reason="end_turn"))

    assert complete(AnthropicLLM("claude-opus-5-6", client=client)).message is None


def test_tool_results_answer_their_calls() -> None:
    llm = AnthropicLLM("claude-opus-5-6", client=FakeClient())

    block = llm.results_message([ToolOutcome("toolu_1", '{"a": 1}', True)])["content"][0]

    assert (block["type"], block["tool_use_id"], block["is_error"]) == (
        "tool_result",
        "toolu_1",
        True,
    )
