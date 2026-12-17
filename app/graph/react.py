"""A small, bounded ReAct loop used by the researcher and analyst workers.

Why not `create_react_agent`? We want, in ~100 lines we fully control:
  * a hard iteration budget and a graceful "answer with what you have" exit,
  * loop detection (the same tool call with the same args is refused),
  * parallel execution of the tool calls in one turn, each with a timeout,
  * tool errors returned to the model as `is_error` results instead of crashing,
  * trace events for the UI.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.graph.events import emit


@dataclass
class ToolRecord:
    name: str
    args: dict
    output: str
    is_error: bool
    duration_ms: int


@dataclass
class ReactResult:
    final: AIMessage
    messages: list[BaseMessage]
    tool_records: list[ToolRecord] = field(default_factory=list)
    iterations: int = 0
    hit_budget: bool = False


def message_text(content: Any) -> str:
    """Plain text from a message's content (str or list of content blocks)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def _signature(name: str, args: dict) -> str:
    return name + ":" + json.dumps(args, sort_keys=True, default=str)


def _short(value: Any, n: int = 160) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


async def _run_tool(tool: BaseTool | None, call: dict, timeout_s: float, agent: str) -> tuple[ToolMessage, ToolRecord]:
    name, args, call_id = call["name"], call.get("args", {}), call["id"]
    emit("tool_start", agent=agent, tool=name, args=_short(args))
    start = time.perf_counter()
    is_error = False
    if tool is None:
        output, is_error = f"Unknown tool {name!r}.", True
    else:
        try:
            result = await asyncio.wait_for(
                tool.ainvoke({"type": "tool_call", "id": call_id, "name": name, "args": args}),
                timeout=timeout_s,
            )
            output = message_text(result.content) if isinstance(result, ToolMessage) else str(result)
            is_error = isinstance(result, ToolMessage) and result.status == "error"
        except asyncio.TimeoutError:
            output, is_error = f"Tool {name} timed out after {timeout_s:.0f}s. Try another source.", True
        except Exception as exc:  # tool errors go back to the model, not up the stack
            output, is_error = f"Tool {name} failed: {exc}", True
    ms = int((time.perf_counter() - start) * 1000)
    emit("tool_end", agent=agent, tool=name, ok=not is_error, duration_ms=ms, preview=_short(output))
    msg = ToolMessage(content=output, tool_call_id=call_id, name=name, status="error" if is_error else "success")
    return msg, ToolRecord(name, args, output, is_error, ms)


async def run_react(
    model: BaseChatModel,
    messages: list[BaseMessage],
    *,
    tools: list[BaseTool],
    server_tools: list[dict] | None = None,
    agent: str,
    max_iterations: int = 5,
    tool_timeout_s: float = 30.0,
) -> ReactResult:
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools([*tools, *(server_tools or [])])
    msgs = list(messages)
    seen: dict[str, int] = {}
    records: list[ToolRecord] = []

    for i in range(1, max_iterations + 1):
        ai: AIMessage = await bound.ainvoke(msgs)
        msgs.append(ai)
        # Anthropic server tools (web_search) run inside the API call; surface them.
        for block in ai.content if isinstance(ai.content, list) else []:
            if isinstance(block, dict) and block.get("type") == "server_tool_use":
                emit("tool_start", agent=agent, tool=block.get("name"), args=_short(block.get("input", {})), server=True)
        stop = (ai.response_metadata or {}).get("stop_reason")
        if stop == "pause_turn":  # long server-tool turn: resend to let it continue
            continue
        if not ai.tool_calls:
            return ReactResult(ai, msgs, records, i)

        tasks = []
        for call in ai.tool_calls:
            sig = _signature(call["name"], call.get("args", {}))
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] > 1:
                emit("loop_detected", agent=agent, tool=call["name"])
                tasks.append(_refuse(call))
            else:
                tasks.append(_run_tool(by_name.get(call["name"]), call, tool_timeout_s, agent))
        results = await asyncio.gather(*tasks)
        for tool_msg, record in results:
            msgs.append(tool_msg)
            if record:
                records.append(record)

    # Budget exhausted: ask for a best-effort answer instead of failing the run.
    emit("budget_exhausted", agent=agent, iterations=max_iterations)
    msgs.append(HumanMessage("Tool budget exhausted. Answer now using only what you have gathered; do not call tools."))
    ai = await bound.ainvoke(msgs)
    msgs.append(ai)
    return ReactResult(ai, msgs, records, max_iterations, hit_budget=True)


async def _refuse(call: dict) -> tuple[ToolMessage, None]:
    return (
        ToolMessage(
            content="You already made this exact call. Use its result, try different arguments, or answer.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        ),
        None,
    )
