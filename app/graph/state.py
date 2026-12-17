"""Graph state and the structured-output schemas the agents produce."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

Route = Literal["planner", "researcher", "analyst", "writer", "FINISH"]


# ------------------------------------------------------------ LLM outputs
class SubQuestionDraft(BaseModel):
    question: str = Field(description="A focused, independently researchable question.")
    rationale: str = Field(description="Why answering this helps answer the main question.")
    needs_analysis: bool = Field(description="True if answering needs numeric computation or comparison.")


class ResearchPlan(BaseModel):
    """Planner output."""

    sub_questions: list[SubQuestionDraft] = Field(description="2-4 sub-questions, most important first.")


class RouteDecision(BaseModel):
    """Supervisor output."""

    next: Route = Field(description="Which worker acts next, or FINISH.")
    reason: str = Field(description="One sentence explaining the choice.")
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Only with next=researcher: new sub-questions that fill gaps in the findings.",
    )


# ------------------------------------------------------------ state pieces
class SubQuestion(BaseModel):
    id: int
    question: str
    rationale: str = ""
    needs_analysis: bool = False


class Source(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""


class Finding(BaseModel):
    sub_question_id: int
    question: str
    summary: str
    sources: list[Source] = Field(default_factory=list)
    error: str | None = None


class ResearchState(TypedDict, total=False):
    question: str
    plan: list[SubQuestion]
    findings: Annotated[list[Finding], operator.add]
    analysis: str | None
    report: str | None
    sources: list[Source]  # numbered bibliography used by the report
    next: Route
    steps: int
    research_rounds: int
    route_log: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]


def pending_sub_questions(state: ResearchState) -> list[SubQuestion]:
    done = {f.sub_question_id for f in state.get("findings", [])}
    return [q for q in state.get("plan", []) if q.id not in done]


def needs_analysis(state: ResearchState) -> bool:
    return any(q.needs_analysis for q in state.get("plan", []))
