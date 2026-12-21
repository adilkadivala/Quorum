"""FastAPI app: POST /research (SSE), GET /runs/{id}, GET /health, and the UI."""

from __future__ import annotations

import json
import logging
import re
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from app.config import Settings, get_settings
from app.runs import LimitExceeded, RunManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).parent / "static"
RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=5, description="The research question.")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("fly-client-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return fwd or (request.client.host if request.client else "unknown")


def _bearer_guard(asgi_app, token: str):
    """Tiny ASGI wrapper: require `Authorization: Bearer <token>` on the MCP mount."""

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            if headers.get(b"authorization", b"").decode() != f"Bearer {token}":
                resp = JSONResponse({"detail": "unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return
        await asgi_app(scope, receive, send)

    return guarded


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    mcp_server = None
    if settings.mcp_http_token:
        from app.mcp_server import mcp as mcp_server

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from app.graph.builder import build_graph
        from app.graph.nodes import Deps
        from app.llm import build_models
        from app.mcp_client import mcp_tools
        from app.persistence import open_checkpointer

        async with AsyncExitStack() as stack:
            checkpointer = await stack.enter_async_context(open_checkpointer(settings.database_url))
            tools = await stack.enter_async_context(mcp_tools())
            if mcp_server is not None:
                await stack.enter_async_context(mcp_server.session_manager.run())
            by_name = {t.name: t for t in tools}
            deps = Deps(
                models=build_models(settings),
                settings=settings,
                research_tools=[by_name[n] for n in ("wikipedia_search", "fetch_url") if n in by_name],
                analysis_tools=[by_name[n] for n in ("calculate",) if n in by_name],
            )
            app.state.manager = RunManager(build_graph(deps, checkpointer), settings)
            app.state.mcp_tool_names = sorted(by_name)
            log.info("ready: mcp tools=%s, checkpointer=%s", sorted(by_name), type(checkpointer).__name__)
            yield

    app = FastAPI(title="Quorum - multi-agent research assistant", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings

    if mcp_server is not None:
        app.mount("/mcp", _bearer_guard(mcp_server.streamable_http_app(), settings.mcp_http_token))

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    async def health(request: Request):
        s: Settings = request.app.state.settings
        return {
            "status": "ok",
            "llm_configured": bool(s.anthropic_api_key),
            "models": {"supervisor": s.supervisor_model, "writer": s.writer_model, "workers": s.worker_model},
            "mcp_tools": getattr(request.app.state, "mcp_tool_names", []),
            "web_search": s.enable_web_search,
            "access_token_required": bool(s.access_token),
        }

    @app.post("/research")
    async def research(
        body: ResearchRequest,
        request: Request,
        x_access_token: str | None = Header(default=None),
    ):
        s: Settings = request.app.state.settings
        manager: RunManager = request.app.state.manager
        question = body.question.strip()
        if len(question) > s.max_question_chars:
            raise HTTPException(422, f"question longer than {s.max_question_chars} characters")
        if s.access_token and x_access_token != s.access_token:
            raise HTTPException(401, "missing or wrong X-Access-Token")
        if not s.anthropic_api_key:
            raise HTTPException(503, "ANTHROPIC_API_KEY is not configured on the server")
        try:
            manager.check_limits(_client_ip(request))
        except LimitExceeded as exc:
            raise HTTPException(429, str(exc), headers={"Retry-After": str(exc.retry_after)}) from exc

        rec = manager.start(question)
        return _sse(manager, rec.id, request)

    @app.get("/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request):
        manager: RunManager = request.app.state.manager
        if run_id not in manager.runs:
            raise HTTPException(404, "run not found or not live in this process")
        return _sse(manager, run_id, request)

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str, request: Request):
        if not RUN_ID_RE.match(run_id):
            raise HTTPException(404, "run not found")
        data = await request.app.state.manager.describe(run_id)
        if data is None:
            raise HTTPException(404, "run not found")
        return data

    return app


def _sse(manager: RunManager, run_id: str, request: Request) -> EventSourceResponse:
    async def gen():
        # The run keeps going if the client disconnects; GET /runs/{id} has the result.
        async for event in manager.subscribe(run_id):
            if await request.is_disconnected():
                return
            yield {"event": event.get("type", "message"), "data": json.dumps(event, default=str)}

    return EventSourceResponse(gen(), ping=15, headers={"X-Run-Id": run_id})


app = create_app()
