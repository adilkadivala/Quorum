"""Supervisor routing: deterministic rules, LLM guardrails and full graph paths."""

import pytest

from app.graph.nodes import apply_guardrails, rule_based_route
from app.graph.state import Finding, ResearchPlan, RouteDecision, SubQuestion, SubQuestionDraft
from tests.fakes import tool_call_msg

PLAN = [SubQuestion(id=1, question="q1"), SubQuestion(id=2, question="q2", needs_analysis=True)]
FINDINGS = [Finding(sub_question_id=1, question="q1", summary="a"), Finding(sub_question_id=2, question="q2", summary="b")]


# ------------------------------------------------------------ pure rules
def test_rule_no_plan_goes_to_planner(settings):
    assert rule_based_route({"question": "x"}, settings)[0] == "planner"


def test_rule_first_research_round_is_automatic(settings):
    assert rule_based_route({"question": "x", "plan": PLAN}, settings)[0] == "researcher"


def test_rule_report_finishes(settings):
    assert rule_based_route({"report": "done", "plan": PLAN}, settings)[0] == "FINISH"


def test_rule_step_budget_forces_writer(settings):
    state = {"plan": PLAN, "steps": settings.max_supervisor_steps}
    assert rule_based_route(state, settings)[0] == "writer"


def test_rule_after_analysis_goes_to_writer(settings):
    state = {"plan": PLAN, "findings": FINDINGS, "research_rounds": 1, "analysis": "x"}
    assert rule_based_route(state, settings)[0] == "writer"


def test_rule_defers_to_llm_after_research(settings):
    state = {"plan": PLAN, "findings": FINDINGS, "research_rounds": 1}
    assert rule_based_route(state, settings) == (None, "")


# ------------------------------------------------------------ guardrails
@pytest.mark.parametrize(
    "decision,state_extra,expected",
    [
        (RouteDecision(next="writer", reason="ok"), {}, "writer"),
        (RouteDecision(next="analyst", reason="nums"), {}, "analyst"),
        (RouteDecision(next="analyst", reason="nums"), {"analysis": "done"}, "writer"),
        (RouteDecision(next="FINISH", reason="x"), {}, "writer"),
        (RouteDecision(next="planner", reason="replan"), {}, "analyst"),  # no replanning; analysis due
        (RouteDecision(next="researcher", reason="more"), {}, "analyst"),  # nothing pending
        (RouteDecision(next="researcher", reason="gap", follow_up_questions=["q3"]), {}, "researcher"),
        (RouteDecision(next="researcher", reason="gap", follow_up_questions=["q3"]), {"research_rounds": 2}, "analyst"),
    ],
)
def test_guardrails(settings, decision, state_extra, expected):
    state = {"plan": PLAN, "findings": FINDINGS, "research_rounds": 1, **state_extra}
    assert apply_guardrails(state, decision, settings)[0] == expected


# ------------------------------------------------------------ full graph
async def test_full_run_plan_research_analyze_write(graph, models):
    models.planner.structured = [
        ResearchPlan(sub_questions=[SubQuestionDraft(question="How big is solar?", rationale="r", needs_analysis=True)])
    ]
    models.researcher.responses = [
        tool_call_msg("wikipedia_search", {"query": "solar capacity"}),
        tool_call_msg("fetch_url", {"url": "https://example.com/solar"}, call_id="call_2"),
        "Solar capacity reached 1,000 GW in 2022 (Fetched page).",
    ]
    models.supervisor.structured = [RouteDecision(next="analyst", reason="numbers to compute")]
    models.analyst.responses = [tool_call_msg("calculate", {"expression": "cagr(230, 1000, 7)"}), "CAGR is about 23%."]
    models.writer.responses = ["# Solar\n\n**Summary** Solar grew fast [1][2]. Bogus claim [9].\n\n## Limitations\nFew sources."]

    out = await graph.ainvoke({"question": "How fast is solar growing?"}, {"configurable": {"thread_id": "t1"}})

    assert [r["next"] for r in out["route_log"]] == ["planner", "researcher", "analyst", "writer"]
    assert [r["decided_by"] for r in out["route_log"]] == ["rule", "rule", "llm", "rule"]
    assert out["analysis"] == "CAGR is about 23%."
    urls = [s.url for s in out["sources"]]
    assert urls == ["https://example.com/solar", "https://en.wikipedia.org/wiki/Solar_power"]
    assert "[9]" not in out["report"], "citation to a non-existent source must be stripped"
    assert "## References" in out["report"] and "https://example.com/solar" in out["report"]
    # analyst's calculate result went back to the model as a tool message
    analyst_second_call = models.analyst.calls[1]
    assert any(getattr(m, "name", None) == "calculate" and "result" in m.content for m in analyst_second_call)


async def test_supervisor_follow_up_adds_sub_question(graph, models):
    models.planner.structured = [ResearchPlan(sub_questions=[SubQuestionDraft(question="q1", rationale="r", needs_analysis=False)])]
    models.researcher.responses = ["answer one", "answer two"]
    models.supervisor.structured = [
        RouteDecision(next="researcher", reason="gap", follow_up_questions=["what about 2024?"]),
        RouteDecision(next="writer", reason="enough"),
    ]
    models.writer.responses = ["# R\n\nDone."]
    out = await graph.ainvoke({"question": "question?"}, {"configurable": {"thread_id": "t2"}})
    assert [q.question for q in out["plan"]] == ["q1", "what about 2024?"]
    assert len(out["findings"]) == 2 and out["research_rounds"] == 2
    assert [r["next"] for r in out["route_log"]] == ["planner", "researcher", "researcher", "writer"]


async def test_supervisor_llm_failure_degrades_to_writer(graph, models):
    models.planner.structured = [ResearchPlan(sub_questions=[SubQuestionDraft(question="q1", rationale="r", needs_analysis=False)])]
    models.researcher.responses = ["answer"]
    models.supervisor.structured = [RuntimeError("API overloaded")]
    models.writer.responses = ["# R\n\nok"]
    out = await graph.ainvoke({"question": "question?"}, {"configurable": {"thread_id": "t3"}})
    assert out["route_log"][-1]["decided_by"] == "fallback"
    assert out["report"].startswith("# R")
    assert any("supervisor" in e for e in out["errors"])


async def test_researcher_failure_is_isolated(graph, models):
    models.planner.structured = [
        ResearchPlan(sub_questions=[
            SubQuestionDraft(question="q1", rationale="r", needs_analysis=False),
            SubQuestionDraft(question="q2", rationale="r", needs_analysis=False),
        ])
    ]
    # One worker gets a good answer; the other runs out of scripted responses and raises.
    models.researcher.responses = ["only one answer"]
    models.supervisor.structured = [RouteDecision(next="writer", reason="enough")]
    models.writer.responses = ["# R\n\nok"]
    out = await graph.ainvoke({"question": "question?"}, {"configurable": {"thread_id": "t4"}})
    errors = [f for f in out["findings"] if f.error]
    assert len(out["findings"]) == 2 and len(errors) == 1
    assert out["report"]


async def test_state_is_checkpointed(graph, models):
    models.planner.structured = [ResearchPlan(sub_questions=[SubQuestionDraft(question="q1", rationale="r", needs_analysis=False)])]
    models.researcher.responses = ["answer"]
    models.supervisor.structured = [RouteDecision(next="writer", reason="enough")]
    models.writer.responses = ["# R\n\nok"]
    cfg = {"configurable": {"thread_id": "persist-me"}}
    await graph.ainvoke({"question": "question?"}, cfg)
    snap = await graph.aget_state(cfg)
    assert snap.values["report"].startswith("# R") and snap.next == ()
