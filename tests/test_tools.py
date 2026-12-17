"""Tools: calculator, web fetch (SSRF guard), resilience, ReAct loop, MCP integration."""

import asyncio
import json

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.graph.nodes import extract_sources, finalize_citations
from app.graph.react import ReactResult, run_react
from app.graph.state import Source
from app.tools import web
from app.tools.calculator import calculate
from app.tools.resilience import CircuitBreaker, CircuitOpenError, ToolError, call_with_resilience
from tests.fakes import ScriptedChatModel, tool_call_msg


# ------------------------------------------------------------ calculator
@pytest.mark.parametrize(
    "expr,expected",
    [("2 + 3 * 4", 14), ("(42.1 - 37.5) / 37.5 * 100", 12.2666666667), ("mean([1, 2, 3, 4])", 2.5),
     ("percent_change(50, 75)", 50.0), ("round(cagr(100, 200, 5), 2)", 14.87), ("sqrt(16) + pi * 0", 4.0)],
)
def test_calculator(expr, expected):
    assert calculate(expr).result == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr", ["__import__('os').system('id')", "open('/etc/passwd')", "().__class__", "9 ** 99999", "1/0", "x + 1", "a" * 600]
)
def test_calculator_rejects_unsafe_or_bad(expr):
    with pytest.raises((ValueError, Exception)):
        calculate(expr)


# ------------------------------------------------------------ web / SSRF
@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "http://localhost:8000", "file:///etc/passwd", "ftp://x.com"])
async def test_ssrf_guard_blocks_internal(url):
    with pytest.raises(ToolError):
        await web.assert_public_url(url)


async def test_fetch_url_extracts_text(monkeypatch):
    async def ok(_url):
        return None

    monkeypatch.setattr(web, "assert_public_url", ok)
    html = "<html><head><title>Solar</title><script>evil()</script></head><body><p>Hello <b>world</b></p></body></html>"
    with respx.mock:
        respx.get("https://example.com/a").respond(200, html=html)
        out = await web.fetch_url("https://example.com/a", 1000)
    assert out.title == "Solar" and "Hello world" in out.text and "evil" not in out.text


async def test_fetch_url_rechecks_redirect_target(monkeypatch):
    checked = []

    async def guard(url):
        checked.append(url)
        if "169.254" in url:
            raise ToolError("non-public")

    monkeypatch.setattr(web, "assert_public_url", guard)
    with respx.mock:
        respx.get("https://example.com/r").respond(302, headers={"location": "http://169.254.169.254/"})
        with pytest.raises(ToolError):
            await web.fetch_url("https://example.com/r")
    assert checked == ["https://example.com/r", "http://169.254.169.254/"]


async def test_wikipedia_search_parses_results():
    payload = {"query": {"search": [{"title": "Solar power", "snippet": "<span>PV</span> energy"}]}}
    with respx.mock:
        respx.get("https://en.wikipedia.org/w/api.php").respond(200, json=payload)
        out = await web.wikipedia_search("solar")
    assert out.results[0].url == "https://en.wikipedia.org/wiki/Solar_power"
    assert out.results[0].snippet == "PV energy"


# ------------------------------------------------------------ resilience
async def test_retries_transient_then_succeeds():
    calls = 0

    async def flaky():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ConnectError("boom")
        return "ok"

    assert await call_with_resilience(flaky, timeout_s=1, attempts=3) == "ok"
    assert calls == 3


async def test_does_not_retry_client_errors():
    calls = 0

    async def bad():
        nonlocal calls
        calls += 1
        req = httpx.Request("GET", "https://x")
        raise httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req))

    with pytest.raises(httpx.HTTPStatusError):
        await call_with_resilience(bad, timeout_s=1, attempts=3)
    assert calls == 1


async def test_timeout_is_enforced():
    async def slow():
        await asyncio.sleep(5)

    with pytest.raises(asyncio.TimeoutError):
        await call_with_resilience(slow, timeout_s=0.05, attempts=1)


async def test_circuit_breaker_opens():
    breaker = CircuitBreaker("x", threshold=2, reset_s=60)

    async def fail():
        raise ValueError("no")

    for _ in range(2):
        with pytest.raises(ValueError):
            await call_with_resilience(fail, timeout_s=1, attempts=1, breaker=breaker)
    with pytest.raises(CircuitOpenError):
        await call_with_resilience(fail, timeout_s=1, attempts=1, breaker=breaker)


# ------------------------------------------------------------ ReAct loop
@tool
def echo(text: str) -> str:
    """Echo text."""
    return text


@tool
async def sleepy(seconds: float) -> str:
    """Sleep."""
    await asyncio.sleep(seconds)
    return "woke"


@tool
def broken(x: int) -> str:
    """Always fails."""
    raise RuntimeError("kaput")


async def test_react_loop_detection_refuses_repeat():
    model = ScriptedChatModel(responses=[
        tool_call_msg("echo", {"text": "hi"}, "c1"),
        tool_call_msg("echo", {"text": "hi"}, "c2"),
        "final",
    ])
    res = await run_react(model, [HumanMessage("go")], tools=[echo], agent="t")
    assert res.final.content == "final" and len(res.tool_records) == 1
    refused = [m for m in res.messages if getattr(m, "tool_call_id", None) == "c2"][0]
    assert refused.status == "error" and "already made" in refused.content


async def test_react_tool_timeout_and_error_go_back_to_model():
    model = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "sleepy", "args": {"seconds": 2}, "id": "a", "type": "tool_call"},
            {"name": "broken", "args": {"x": 1}, "id": "b", "type": "tool_call"},
            {"name": "nope", "args": {}, "id": "c", "type": "tool_call"},
        ]),
        "recovered",
    ])
    res = await run_react(model, [HumanMessage("go")], tools=[sleepy, broken], agent="t", tool_timeout_s=0.05)
    assert res.final.content == "recovered"
    assert all(r.is_error for r in res.tool_records) and len(res.tool_records) == 3
    assert "timed out" in res.tool_records[0].output


async def test_react_budget_exhausted_forces_answer():
    model = ScriptedChatModel(responses=[
        tool_call_msg("echo", {"text": "1"}, "c1"),
        tool_call_msg("echo", {"text": "2"}, "c2"),
        "best effort",
    ])
    res = await run_react(model, [HumanMessage("go")], tools=[echo], agent="t", max_iterations=2)
    assert res.hit_budget and res.final.content == "best effort"


# ------------------------------------------------------------ sources & citations
def test_extract_sources_from_web_search_and_mcp():
    ai = AIMessage(content=[
        {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "solar"}},
        {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
            {"type": "web_search_result", "url": "https://iea.org/a", "title": "IEA"},
            {"type": "web_search_result", "url": "https://b.com", "title": "B"},
        ]},
        {"type": "text", "text": "Solar grew.", "citations": [
            {"type": "web_search_result_location", "url": "https://iea.org/a", "title": "IEA", "cited_text": "grew"}
        ]},
    ])
    from app.graph.react import ToolRecord

    rec = ToolRecord("fetch_url", {}, json.dumps({"url": "https://c.com", "title": "C", "text": "t"}), False, 5)
    srcs = extract_sources(ReactResult(final=ai, messages=[ai], tool_records=[rec]))
    assert [s.url for s in srcs] == ["https://iea.org/a", "https://c.com", "https://b.com"]


def test_finalize_citations_strips_invalid_and_appends_refs():
    sources = [Source(url="https://a.com", title="A"), Source(url="https://b.com", title="B")]
    body, stats = finalize_citations("Claim [1]. Other [2][7].", sources)
    assert "[7]" not in body and stats["invalid_removed"] == [7] and stats["cited"] == [1, 2]
    assert body.endswith("2. [B](https://b.com)\n")


# ------------------------------------------------------------ MCP (real stdio subprocess)
async def test_mcp_server_tools_via_langchain_adapters():
    from app.mcp_client import mcp_tools

    async with mcp_tools() as tools:
        names = {t.name for t in tools}
        assert names == {"calculate", "fetch_url", "wikipedia_search"}
        calc = next(t for t in tools if t.name == "calculate")
        # Pydantic-derived JSON schema made it across the protocol
        assert calc.args_schema["properties"]["expression"]["maxLength"] == 500
        msg = await calc.ainvoke({"type": "tool_call", "id": "1", "name": "calculate", "args": {"expression": "percent_change(80, 100)"}})
        assert json.loads(msg.content[0]["text"] if isinstance(msg.content, list) else msg.content)["result"] == 25.0
        bad = await calc.ainvoke({"type": "tool_call", "id": "2", "name": "calculate", "args": {"expression": "__import__('os')"}})
        assert bad.status == "error"
        ssrf = next(t for t in tools if t.name == "fetch_url")
        blocked = await ssrf.ainvoke({"type": "tool_call", "id": "3", "name": "fetch_url", "args": {"url": "http://169.254.169.254/"}})
        assert blocked.status == "error"
