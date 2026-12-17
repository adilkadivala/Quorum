"""HTTP API: /health, POST /research (SSE), GET /runs/{id}, limits."""

import json

import pytest
from fastapi.testclient import TestClient

from app.graph.state import ResearchPlan, RouteDecision, SubQuestionDraft
from app.main import create_app
from app.runs import RunManager


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for chunk in text.replace("\r\n", "\n").split("\n\n"):
        etype, data = "message", ""
        for line in chunk.split("\n"):
            if line.startswith("event:"):
                etype = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((etype, json.loads(data)))
    return events


@pytest.fixture
def client(graph, settings):
    app = create_app(settings)
    app.state.manager = RunManager(graph, settings)  # skip lifespan: no MCP subprocess, no real LLM
    return TestClient(app)


def script_happy_path(models):
    models.planner.structured = [ResearchPlan(sub_questions=[SubQuestionDraft(question="q1", rationale="r", needs_analysis=False)])]
    models.researcher.responses = ["Solar is big (Fetched page)."]
    models.supervisor.structured = [RouteDecision(next="writer", reason="enough")]
    models.writer.responses = ["# Report\n\nSolar is big."]


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True
    assert body["models"]["supervisor"] == "claude-sonnet-5-5" and body["models"]["workers"] == "claude-haiku-5-5"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Agent trace" in r.text


def test_research_streams_events_and_run_is_retrievable(client, models):
    script_happy_path(models)
    with client.stream("POST", "/research", json={"question": "How big is solar power?"}) as r:
        assert r.status_code == 200
        run_id = r.headers["x-run-id"]
        text = "".join(r.iter_text())
    events = parse_sse(text)
    types = [t for t, _ in events]
    assert types[0] == "run_started" and types[-1] == "done"
    assert {"route", "plan", "agent_start", "finding", "node_end", "report"} <= set(types)
    assert events[-1][1]["status"] == "completed"
    report = next(d for t, d in events if t == "report")
    assert report["report"].startswith("# Report")

    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed" and run["question"] == "How big is solar power?"
    assert [r["next"] for r in run["route_log"]] == ["planner", "researcher", "writer"]
    assert run["findings"][0]["summary"].startswith("Solar is big")
    assert run["trace"] and all(e["type"] != "token" for e in run["trace"])


def test_failed_run_reports_error_event(client, models):
    models.planner.structured = [RuntimeError("planner exploded")]
    with client.stream("POST", "/research", json={"question": "Will this fail?"}) as r:
        events = parse_sse("".join(r.iter_text()))
    assert events[-1][1]["status"] == "failed"
    assert any(t == "error" and "planner exploded" in d["message"] for t, d in events)


def test_unknown_run_404(client):
    assert client.get("/runs/" + "0" * 32).status_code == 404
    assert client.get("/runs/not-a-run").status_code == 404


def test_validation_and_limits(graph, settings, models):
    settings.rate_limit_per_hour = 1
    settings.access_token = "s3cret"
    app = create_app(settings)
    app.state.manager = RunManager(graph, settings)
    c = TestClient(app)
    assert c.post("/research", json={"question": "hi"}).status_code == 422  # too short
    assert c.post("/research", json={"question": "x" * 600}, headers={"X-Access-Token": "s3cret"}).status_code == 422
    assert c.post("/research", json={"question": "valid question"}).status_code == 401
    script_happy_path(models)
    with c.stream("POST", "/research", json={"question": "valid question"}, headers={"X-Access-Token": "s3cret"}) as r:
        assert r.status_code == 200
        "".join(r.iter_text())
    r = c.post("/research", json={"question": "valid question"}, headers={"X-Access-Token": "s3cret"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_missing_api_key_returns_503(graph, settings):
    settings.anthropic_api_key = None
    app = create_app(settings)
    app.state.manager = RunManager(graph, settings)
    assert TestClient(app).post("/research", json={"question": "valid question"}).status_code == 503
