"""Scripted fakes for LLMs and tools so tests never call the network."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Returns queued responses in order. `bind_tools` returns self;
    `with_structured_output` pops a queued pydantic object (or raises it)."""

    responses: list[Any] = Field(default_factory=list)
    structured: list[Any] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        msg = self.responses.pop(0)
        if isinstance(msg, str):
            msg = AIMessage(content=msg)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self

    def with_structured_output(self, schema, **kwargs):
        def _pop(_input):
            self.calls.append(_input if isinstance(_input, list) else [_input])
            if not self.structured:
                raise AssertionError(f"no structured response queued for {schema.__name__}")
            item = self.structured.pop(0)
            if isinstance(item, Exception):
                raise item
            assert isinstance(item, schema), f"expected {schema.__name__}, got {type(item).__name__}"
            return item

        return RunnableLambda(_pop)


def tool_call_msg(name: str, args: dict, call_id: str = "call_1", text: str = "") -> AIMessage:
    return AIMessage(content=text, tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@tool
def wikipedia_search(query: str, limit: int = 5) -> str:
    """Fake Wikipedia search."""
    import json

    return json.dumps(
        {"query": query, "results": [{"title": "Solar power", "url": "https://en.wikipedia.org/wiki/Solar_power", "snippet": "PV"}]}
    )


@tool
def fetch_url(url: str, max_chars: int = 6000) -> str:
    """Fake fetch."""
    import json

    return json.dumps({"url": url, "title": "Fetched page", "text": "Capacity reached 1,000 GW in 2022.", "truncated": False})


@tool
def calculate(expression: str) -> str:
    """Real calculator behind a fake tool wrapper."""
    from app.tools.calculator import calculate as calc

    return calc(expression).model_dump_json()
