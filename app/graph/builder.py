"""Assemble the supervisor graph.

    START -> supervisor -> {planner | researcher | analyst | writer | END}
    planner/researcher/analyst -> supervisor
    writer -> END
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import Deps, make_analyst, make_planner, make_researcher, make_supervisor, make_writer
from app.graph.state import ResearchState

ROUTES = {"planner": "planner", "researcher": "researcher", "analyst": "analyst", "writer": "writer", "FINISH": END}


def route_from_supervisor(state: ResearchState) -> str:
    return state.get("next", "FINISH")


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(ResearchState)
    g.add_node("supervisor", make_supervisor(deps))
    g.add_node("planner", make_planner(deps))
    g.add_node("researcher", make_researcher(deps))
    g.add_node("analyst", make_analyst(deps))
    g.add_node("writer", make_writer(deps))

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_from_supervisor, ROUTES)
    for worker in ("planner", "researcher", "analyst"):
        g.add_edge(worker, "supervisor")
    g.add_edge("writer", END)
    return g.compile(checkpointer=checkpointer)
