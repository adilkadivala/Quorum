# Quorum: multi-agent research assistant

Ask a research question. A LangGraph **supervisor** sends it to Claude worker agents: a **planner**, parallel **web researchers**, a quantitative **analyst** and a **writer**. You watch the agent trace live, and you get a Markdown report whose citations point only at sources the tools actually returned.

**Live demo:** _not deployed yet_ <!-- LIVE_URL -->

Stack: Python 3.12, FastAPI, LangGraph, LangChain (`langchain-anthropic`, `langchain-mcp-adapters`), the `mcp` Python SDK, and Claude (Sonnet 5.5 and Haiku 5.5).

## Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>(live trace + report)"] -- "POST /research (SSE)" --> API[FastAPI]
    API -- "GET /runs/{id}" --> CK
    API --> RM["RunManager<br/>background task, event fan-out,<br/>rate limits"]
    RM --> G

    subgraph G["LangGraph StateGraph"]
        S{{"Supervisor<br/>Sonnet 5.5<br/>rules first, then LLM"}}
        P["Planner<br/>Haiku 5.5"]
        R["Researchers (parallel)<br/>Haiku 5.5 · ReAct"]
        A["Analyst<br/>Haiku 5.5 · ReAct"]
        W["Writer<br/>Sonnet 5.5"]
        S --> P & R & A & W
        P & R & A --> S
    end

    G <--> CK[("Checkpointer<br/>SQLite / Postgres")]
    R -- "web_search (server tool)" --> CL[(Anthropic API)]
    R -- "wikipedia_search, fetch_url" --> MCP
    A -- "calculate" --> MCP
    MCP["MCP server (FastMCP)<br/>stdio subprocess<br/>+ optional /mcp HTTP"] --> WEB((Public web))
```

How one run goes:

1. **Supervisor** decides the next step. Code decides the obvious steps (no plan → planner, first research pass → researcher, analysis done → writer). Sonnet is called only for the judgement call after research: research more (with follow-up questions), analyze, or write. Guardrails then clamp its choice: no re-planning, a research-round budget, a step budget, and no FINISH before a report exists.
2. **Planner** (structured output → `ResearchPlan`) splits the question into 2–4 sub-questions and flags which ones need numbers.
3. **Researchers** run one bounded ReAct loop per sub-question, concurrently (semaphore = 3). Tools: Anthropic's server-side `web_search`, plus MCP `wikipedia_search` and `fetch_url`.
4. **Analyst** runs only when it is needed. It calls the MCP `calculate` tool for every number (growth rates, CAGR, deltas).
5. **Writer** gets the findings plus a numbered, de-duplicated source list and writes the report. Code then removes any `[n]` that does not exist and appends the References section from real tool results.

Each step is checkpointed under `thread_id = run_id`. Trace events (`route`, `plan`, `tool_start`/`tool_end`, `finding`, `citations`, writer `token`s, `report`, `done`) stream to the browser over SSE.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/research` | Body `{"question": "..."}`. Starts a run and streams its events as SSE. The `X-Run-Id` response header holds the run ID. If `ACCESS_TOKEN` is set, send it in `X-Access-Token`. |
| `GET` | `/runs/{id}` | The run's status, plan, findings, analysis, report, sources, route log, errors and trace, read from the checkpointer. Runs from before a restart still work. |
| `GET` | `/runs/{id}/events` | Re-attach to a live run's SSE stream: replays past events, then follows. |
| `GET` | `/health` | Liveness, configured models, MCP tools that loaded. |
| `POST` | `/mcp/` | Only when `MCP_HTTP_TOKEN` is set: the same MCP server over streamable HTTP (Bearer auth). |

```bash
curl -N -X POST localhost:8000/research -H 'content-type: application/json' \
  -d '{"question":"How has global solar PV capacity grown since 2015?"}'
```

## Run locally

```bash
cp .env.example .env        # then set ANTHROPIC_API_KEY
uv sync
uv run uvicorn app.main:app --reload
# open http://localhost:8000
```

Run the MCP server on its own, for example from MCP Inspector or Claude Desktop:

```bash
uv run python -m app.mcp_server
```

Docker:

```bash
docker build -t quorum .
docker run -p 8080:8080 -e ANTHROPIC_API_KEY=... -v ra-data:/data quorum
```

## Configuration

Every setting is an environment variable; see [.env.example](.env.example). The main ones:

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required for runs. |
| `SUPERVISOR_MODEL` / `WRITER_MODEL` / `WORKER_MODEL` | `claude-sonnet-5-5` / `claude-sonnet-5-5` / `claude-haiku-5-5` | |
| `ENABLE_WEB_SEARCH` | `true` | Anthropic server-side web search. If `false`, researchers use only the MCP Wikipedia and fetch tools. |
| `DATABASE_URL` | `data/checkpoints.sqlite` | A `postgresql://…` URL switches to `AsyncPostgresSaver`. |
| `ACCESS_TOKEN`, `RATE_LIMIT_PER_HOUR`, `DAILY_RUN_CAP`, `MAX_CONCURRENT_RUNS` | unset, 5, 100, 3 | Cost guards for the public demo. |

