import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.graph.builder import build_graph
from app.graph.nodes import Deps
from app.llm import Models
from tests.fakes import ScriptedChatModel, calculate, fetch_url, wikipedia_search


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        anthropic_api_key="test-key",
        enable_web_search=False,
        max_supervisor_steps=8,
        max_research_rounds=2,
        max_react_iterations=3,
        rate_limit_per_hour=100,
        database_url=":memory:",
    )


@pytest.fixture
def models() -> Models:
    return Models(
        supervisor=ScriptedChatModel(),
        planner=ScriptedChatModel(),
        researcher=ScriptedChatModel(),
        analyst=ScriptedChatModel(),
        writer=ScriptedChatModel(),
    )


@pytest.fixture
def deps(models, settings) -> Deps:
    return Deps(models=models, settings=settings, research_tools=[wikipedia_search, fetch_url], analysis_tools=[calculate])


@pytest.fixture
def graph(deps):
    return build_graph(deps, InMemorySaver())
