"""Graph nodes: supervisor + four workers."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from app.config import Settings
from app.graph import prompts
from app.graph.events import emit
from app.graph.react import ReactResult, message_text, run_react
from app.graph.state import (
    Finding,
    ResearchPlan,
    ResearchState,
    RouteDecision,
    Source,
    SubQuestion,
    SubQuestionDraft,
    needs_analysis,
    pending_sub_questions,
)
from app.llm import Models

log = logging.getLogger(__name__)


@dataclass
class Deps:
    """Everything nodes need, injected so tests can pass fakes."""

    models: Models
    settings: Settings
    research_tools: list[BaseTool]
    analysis_tools: list[BaseTool]


# ====================================================================== routing
def rule_based_route(state: ResearchState, settings: Settings) -> tuple[str | None, str]:
    """Decisions code can make without spending an LLM call."""
    if state.get("report"):
        return "FINISH", "report is written"
    if state.get("steps", 0) >= settings.max_supervisor_steps:
        return "writer", "step budget reached; writing with what we have"
    if not state.get("plan"):
        return "planner", "no plan yet"
    if pending_sub_questions(state) and state.get("research_rounds", 0) == 0:
        return "researcher", "plan has unresearched sub-questions"
    if state.get("analysis"):
        return "writer", "analysis is the last step before writing"
    return None, ""


def apply_guardrails(state: ResearchState, decision: RouteDecision, settings: Settings) -> tuple[str, str]:
    """Clamp the LLM's choice to something valid for the current state."""
    nxt, reason = decision.next, decision.reason
    analysis_due = needs_analysis(state) and not state.get("analysis")
    after_research = "analyst" if analysis_due else "writer"

    if nxt == "planner":  # no re-planning loops
        nxt, reason = ("researcher", reason) if decision.follow_up_questions else (after_research, "plan already exists")
    if nxt == "researcher":
        if state.get("research_rounds", 0) >= settings.max_research_rounds:
            return after_research, "research round budget reached"
        if not decision.follow_up_questions and not pending_sub_questions(state):
            return after_research, "nothing left to research"
    if nxt == "analyst" and state.get("analysis"):
        return "writer", "analysis already done"
    if nxt == "FINISH":
        return "writer", "report not written yet"
    return nxt, reason


def _findings_digest(state: ResearchState, max_chars: int = 1200) -> str:
    lines = []
    for f in state.get("findings", []):
        status = f"ERROR: {f.error}" if f.error else f.summary[:max_chars]
        lines.append(f"[Q{f.sub_question_id}] {f.question}\n  sources: {len(f.sources)}\n  {status}")
    return "\n".join(lines) or "(none)"


def make_supervisor(deps: Deps):
    async def supervisor(state: ResearchState) -> dict:
        steps = state.get("steps", 0) + 1
        route, reason = rule_based_route(state, deps.settings)
        decided_by = "rule"
        update: dict = {"steps": steps}

        if route is None:
            decided_by = "llm"
            plan = "\n".join(f"Q{q.id}: {q.question}" for q in state.get("plan", []))
            prompt = (
                f"Question: {state['question']}\n\nPlan:\n{plan}\n\nFindings:\n{_findings_digest(state)}\n\n"
                f"Analysis done: {'yes' if state.get('analysis') else 'no'}. "
                f"Research rounds used: {state.get('research_rounds', 0)}/{deps.settings.max_research_rounds}."
            )
            try:
                decision: RouteDecision = await deps.models.supervisor.with_structured_output(
                    RouteDecision, method="json_schema"
                ).ainvoke([SystemMessage(prompts.SUPERVISOR), HumanMessage(prompt)])
            except Exception as exc:  # degrade to a safe default instead of failing the run
                log.warning("supervisor LLM failed: %s", exc)
                decided_by = "fallback"
                decision = RouteDecision(next="writer", reason=f"supervisor error ({type(exc).__name__})")
                update["errors"] = [f"supervisor: {exc}"]
            route, reason = apply_guardrails(state, decision, deps.settings)
            if route == "researcher" and decision.follow_up_questions:
                plan_list = list(state.get("plan", []))
                next_id = max((q.id for q in plan_list), default=0) + 1
                for i, q in enumerate(decision.follow_up_questions[:2]):
                    plan_list.append(SubQuestion(id=next_id + i, question=q, rationale="follow-up from supervisor"))
                update["plan"] = plan_list

        emit("route", next=route, reason=reason, decided_by=decided_by, step=steps)
        update["next"] = route
        update["route_log"] = [{"step": steps, "next": route, "reason": reason, "decided_by": decided_by}]
        return update

    return supervisor


# ====================================================================== workers
def make_planner(deps: Deps):
    async def planner(state: ResearchState) -> dict:
        emit("agent_start", agent="planner")
        plan: ResearchPlan = await deps.models.planner.with_structured_output(
            ResearchPlan, method="json_schema"
        ).ainvoke([SystemMessage(prompts.PLANNER), HumanMessage(state["question"])])
        drafts = plan.sub_questions[: deps.settings.max_sub_questions] or []
        if not drafts:  # never leave the graph without a plan
            drafts = [SubQuestionDraft(question=state["question"], rationale="fallback: plan was empty", needs_analysis=False)]
        subs = [
            SubQuestion(id=i + 1, question=d.question, rationale=d.rationale, needs_analysis=d.needs_analysis)
            for i, d in enumerate(drafts)
        ]
        emit("plan", sub_questions=[s.model_dump() for s in subs])
        return {"plan": subs}

    return planner


def extract_sources(result: ReactResult) -> list[Source]:
    """Collect sources from what the tools actually returned (never from model text):
    web_search citations/results inside AI messages, and JSON from MCP tools."""
    cited: dict[str, Source] = {}
    searched: dict[str, Source] = {}
    for msg in result.messages:
        content = msg.content if isinstance(msg.content, list) else []
        for block in content:
            if not isinstance(block, dict):
                continue
            for c in block.get("citations") or []:
                if isinstance(c, dict) and c.get("url"):
                    cited.setdefault(c["url"], Source(url=c["url"], title=c.get("title") or "", snippet=(c.get("cited_text") or "")[:300]))
            if block.get("type") == "web_search_tool_result" and isinstance(block.get("content"), list):
                for r in block["content"]:
                    if isinstance(r, dict) and r.get("url"):
                        searched.setdefault(r["url"], Source(url=r["url"], title=r.get("title") or ""))
    for rec in result.tool_records:
        if rec.is_error:
            continue
        try:
            data = json.loads(rec.output)
        except (json.JSONDecodeError, TypeError):
            continue
        if rec.name == "fetch_url" and isinstance(data, dict) and data.get("url"):
            cited.setdefault(data["url"], Source(url=data["url"], title=data.get("title", ""), snippet=data.get("text", "")[:300]))
        elif rec.name == "wikipedia_search" and isinstance(data, dict):
            for r in data.get("results", [])[:3]:
                searched.setdefault(r["url"], Source(url=r["url"], title=r["title"], snippet=r.get("snippet", "")))
    sources = list(cited.values())
    for url, s in searched.items():
        if url not in cited and len(sources) < 6:
            sources.append(s)
    return sources


def make_researcher(deps: Deps):
    server_tools = []
    if deps.settings.enable_web_search:
        server_tools.append({"type": "web_search_20260318", "name": "web_search", "max_uses": deps.settings.web_search_max_uses})

    async def research_one(sq: SubQuestion, question: str, sem: asyncio.Semaphore) -> Finding:
        async with sem:
            emit("agent_start", agent="researcher", sub_question_id=sq.id, question=sq.question)
            try:
                result = await run_react(
                    deps.models.researcher,
                    [
                        SystemMessage(prompts.RESEARCHER),
                        HumanMessage(f"Overall question (context only): {question}\n\nYour sub-question: {sq.question}"),
                    ],
                    tools=deps.research_tools,
                    server_tools=server_tools,
                    agent=f"researcher#{sq.id}",
                    max_iterations=deps.settings.max_react_iterations,
                    tool_timeout_s=deps.settings.tool_timeout_s,
                )
                finding = Finding(
                    sub_question_id=sq.id,
                    question=sq.question,
                    summary=message_text(result.final.content).strip() or "(no answer)",
                    sources=extract_sources(result),
                )
            except Exception as exc:
                log.exception("researcher failed for Q%s", sq.id)
                finding = Finding(sub_question_id=sq.id, question=sq.question, summary="", error=f"{type(exc).__name__}: {exc}")
            emit("finding", sub_question_id=sq.id, sources=len(finding.sources), error=finding.error, preview=finding.summary[:200])
            return finding

    async def researcher(state: ResearchState) -> dict:
        pending = pending_sub_questions(state)
        sem = asyncio.Semaphore(deps.settings.research_concurrency)
        findings = await asyncio.gather(*(research_one(sq, state["question"], sem) for sq in pending))
        errors = [f"researcher Q{f.sub_question_id}: {f.error}" for f in findings if f.error]
        return {"findings": list(findings), "research_rounds": state.get("research_rounds", 0) + 1, "errors": errors}

    return researcher


def make_analyst(deps: Deps):
    server_tools = []
    if deps.settings.enable_code_execution:
        server_tools.append({"type": "code_execution_20260521", "name": "code_execution"})

    async def analyst(state: ResearchState) -> dict:
        emit("agent_start", agent="analyst")
        findings = "\n\n".join(f"[Q{f.sub_question_id}] {f.question}\n{f.summary}" for f in state.get("findings", []) if not f.error)
        try:
            result = await run_react(
                deps.models.analyst,
                [SystemMessage(prompts.ANALYST), HumanMessage(f"Question: {state['question']}\n\nFindings:\n{findings}")],
                tools=deps.analysis_tools,
                server_tools=server_tools,
                agent="analyst",
                max_iterations=deps.settings.max_react_iterations,
                tool_timeout_s=deps.settings.tool_timeout_s,
            )
            return {"analysis": message_text(result.final.content).strip()}
        except Exception as exc:
            log.exception("analyst failed")
            return {"analysis": f"(analysis unavailable: {type(exc).__name__})", "errors": [f"analyst: {exc}"]}

    return analyst


CITATION_RE = re.compile(r"\[(\d{1,3})\]")


def number_sources(findings: list[Finding]) -> tuple[list[Source], dict[int, list[int]]]:
    """Global, de-duplicated bibliography plus which numbers belong to each finding."""
    sources: list[Source] = []
    index: dict[str, int] = {}
    per_finding: dict[int, list[int]] = {}
    for f in findings:
        nums = []
        for s in f.sources:
            if s.url not in index:
                sources.append(s)
                index[s.url] = len(sources)
            nums.append(index[s.url])
        per_finding[f.sub_question_id] = nums
    return sources, per_finding


def finalize_citations(markdown: str, sources: list[Source]) -> tuple[str, dict]:
    """Strip citation numbers that do not exist and append a References section
    generated from real tool results, so the model can never fabricate a URL."""
    valid = set(range(1, len(sources) + 1))
    invalid: list[int] = []

    def _fix(m: re.Match) -> str:
        n = int(m.group(1))
        if n in valid:
            return m.group(0)
        invalid.append(n)
        return ""

    body = CITATION_RE.sub(_fix, markdown).rstrip()
    cited = sorted({int(n) for n in CITATION_RE.findall(body)} & valid)
    if sources:
        refs = "\n".join(f"{i}. [{s.title or s.url}]({s.url})" for i, s in enumerate(sources, 1))
        body += "\n\n## References\n\n" + refs + "\n"
    return body, {"cited": cited, "invalid_removed": sorted(set(invalid)), "total_sources": len(sources)}


def make_writer(deps: Deps):
    async def writer(state: ResearchState) -> dict:
        emit("agent_start", agent="writer")
        findings = [f for f in state.get("findings", []) if not f.error]
        sources, per_finding = number_sources(findings)
        blocks = []
        for f in findings:
            refs = " ".join(f"[{n}]" for n in per_finding.get(f.sub_question_id, [])) or "(no sources)"
            blocks.append(f"### Q{f.sub_question_id}: {f.question}\nSources: {refs}\n{f.summary}")
        bib = "\n".join(f"[{i}] {s.title} — {s.url}" for i, s in enumerate(sources, 1)) or "(no sources found)"
        prompt = (
            f"Question: {state['question']}\n\n## Findings\n" + ("\n\n".join(blocks) or "(none)") +
            f"\n\n## Analysis\n{state.get('analysis') or '(none)'}\n\n## Source list\n{bib}"
        )
        ai = await deps.models.writer.ainvoke([SystemMessage(prompts.WRITER), HumanMessage(prompt)])
        if (ai.response_metadata or {}).get("stop_reason") == "refusal":
            text = "# Report unavailable\n\nThe model declined to write this report."
        else:
            text = message_text(ai.content).strip()
        report, stats = finalize_citations(text, sources)
        emit("citations", **stats)
        return {"report": report, "sources": sources, "next": "FINISH"}

    return writer
