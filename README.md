# Multi-agent research assistant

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
docker build -t research-assistant .
docker run -p 8080:8080 -e ANTHROPIC_API_KEY=... -v ra-data:/data research-assistant
```

## Tests

```bash
uv run pytest
```

57 tests, no network calls and no API key. LLMs are replaced by a scripted `BaseChatModel` (`tests/fakes.py`) that supports `bind_tools` and `with_structured_output`. Coverage:

- **Routing**: rule-based routes, every guardrail clamp, and full graph runs (plan → research → analyze → write, supervisor follow-up questions, supervisor LLM failure falls back to the writer, one researcher failing while the other succeeds, checkpoint state).
- **Tools**: calculator safety (rejects `__import__`, huge exponents), the SSRF guard (blocks localhost, `169.254.169.254`, `file://`, redirects into private ranges), HTML extraction, retry only on transient errors, timeouts, the circuit breaker, ReAct loop detection, tool timeouts and errors returned to the model, the iteration budget.
- **MCP**: starts the real MCP server over stdio, loads its tools through `langchain-mcp-adapters`, checks that the Pydantic schema came across, and checks that errors come back as `is_error`.
- **API**: the SSE event sequence, `GET /runs/{id}`, failed runs, validation, the access token, rate limits (`429` + `Retry-After`), and `503` when no key is set.

## Configuration

Every setting is an environment variable; see [.env.example](.env.example). The main ones:

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required for runs. |
| `SUPERVISOR_MODEL` / `WRITER_MODEL` / `WORKER_MODEL` | `claude-sonnet-5-5` / `claude-sonnet-5-5` / `claude-haiku-5-5` | |
| `ENABLE_WEB_SEARCH` | `true` | Anthropic server-side web search. If `false`, researchers use only the MCP Wikipedia and fetch tools. |
| `DATABASE_URL` | `data/checkpoints.sqlite` | A `postgresql://…` URL switches to `AsyncPostgresSaver`. |
| `ACCESS_TOKEN`, `RATE_LIMIT_PER_HOUR`, `DAILY_RUN_CAP`, `MAX_CONCURRENT_RUNS` | unset, 5, 100, 3 | Cost guards for the public demo. |

## Deploy

The app is one container with a volume for the SQLite checkpoints. On Fly.io ([fly.toml](fly.toml)):

```bash
fly launch --no-deploy --copy-config --name <app-name>
fly volumes create research_data --size 1
fly secrets set ANTHROPIC_API_KEY=...
fly deploy
```

## Design decisions & interview talking points

**Why a supervisor, and why hybrid routing.** A supervisor gives one place for control flow, budgets and observability; worker agents stay small and single-purpose. Most routing decisions are mechanical, though, so `rule_based_route` handles them in code and the LLM is consulted only where judgement is needed ("is this evidence enough?"). This saves a Sonnet call per step and makes the graph testable. The LLM's answer goes through `apply_guardrails`, because a router that can say "planner" forever is an infinite loop with a bill attached.

**Model tiering.** Sonnet 5.5 does the two reasoning-heavy jobs: routing judgement and synthesis. Haiku 5.5 does the high-volume worker loops, which are mostly reading and tool calls; it costs about 1/20 as much as Sonnet. Effort is set per role (`low` for routing, planning and research; `medium` for the analyst and writer). Sonnet requests turn on server-side refusal fallback (`fallbacks: "default"`).

**Structured tool calling.** Planner and supervisor outputs use Claude's native structured outputs (`with_structured_output(..., method="json_schema")`), not forced tool choice: Sonnet 5.5 rejects forced `tool_choice`, and native structured output enforces the schema while generating. Tool inputs are Pydantic models (`CalculateInput`, `FetchUrlInput`, `WikiSearchInput`). FastMCP turns them into JSON Schema, and they reach the model through the adapter with constraints such as `maxLength` intact (a test checks this).

**MCP as the tool boundary.** Tools live in a separate MCP server process, not inside the agent code. Any MCP client (Claude Desktop, the Inspector, another agent) can reuse them, and they can be versioned and deployed on their own schedule. The graph talks to the server over **stdio** through `langchain-mcp-adapters` and keeps **one long-lived session**: the adapter's default `get_tools()` starts a new process for every call. The same server can also be mounted over **streamable HTTP** (stateless mode, Bearer auth) for remote clients. That shows the transport trade-off: stdio for local, trusted, low-latency use; HTTP for remote, multi-client use that needs auth.

**Reliability: timeouts, retries, circuit breakers.**
- Each tool call has a client-side timeout (`asyncio.wait_for`) and a server-side timeout.
- Retries use jittered exponential backoff (tenacity), and only for transient errors (network errors, timeouts, 429, 5xx). A 4xx or a validation error is never retried.
- Each upstream has a circuit breaker (closed → open → half-open), so a dead site cannot cause a retry storm.
- Every tool failure goes back to the model as an `is_error` tool result, so the agent can try another source instead of crashing the run.
- LLM calls use SDK retries and a request timeout. The whole run has a hard deadline.

**Bounded agent loops.** I wrote the small ReAct loop in `app/graph/react.py` myself instead of using `create_react_agent`, to get explicit control over:
- an iteration budget that ends in an "answer with what you have" turn instead of an exception,
- loop detection (an identical repeated call is refused with a hint),
- parallel execution of tool calls within one turn,
- `pause_turn` handling for server tools,
- trace events.

The interview books name these as the standard failure modes of agent loops: infinite loops, repeated calls, silent tool failure.

**Graceful degradation and fault isolation.**
- If the supervisor's LLM call fails, the run falls back to the writer.
- A failed researcher yields a `Finding` with an `error`, and the other sub-questions carry on.
- If the planner returns an empty plan, the original question becomes the only sub-question.
- If the writer refuses, the run returns a clear placeholder.

**Grounded citations.** Sources are taken from what the tools returned (web-search citations and results, `fetch_url` and Wikipedia JSON), never parsed from model prose. The writer sees a numbered list; code removes out-of-range `[n]` markers and generates the References list itself. The model therefore cannot invent a URL, and the trace reports citation coverage.

**Security: tool and MCP attack surface.**
- `fetch_url` is a classic SSRF vector. It resolves the host and rejects private, loopback, link-local and metadata addresses, and checks again after every redirect.
- `calculate` walks a whitelisted AST; there is no `eval`, and exponents and magnitudes are capped.
- Fetched pages are marked as untrusted in every prompt (indirect prompt injection), and tools carry MCP annotations (`readOnlyHint`, `idempotentHint`).
- The HTTP MCP mount is off by default and requires a token.
- The public demo has per-IP rate limits, a daily cap, a concurrency cap and an optional access token, because an open endpoint that spends your API key is a denial-of-wallet risk.

**State and persistence.** The graph state is a typed `TypedDict` with reducers: append-only `findings`, `route_log` and `errors`, which makes parallel writes and audit trails simple. Each run is a checkpointer thread, so `GET /runs/{id}` works after a restart. Swapping SQLite for Postgres changes one environment variable. A natural next step is resuming interrupted runs or adding human-in-the-loop review with `interrupt()`, both from the same checkpoints.

**Streaming UX.** LangGraph `astream` with `stream_mode=["updates", "custom", "messages"]` carries node transitions, custom trace events (emitted inside nodes with `get_stream_writer`) and the writer's tokens. The run executes as a background task that is separate from the HTTP connection. A dropped client does not kill the run; it can re-attach via `/runs/{id}/events` or fetch the result.

**Context engineering.** Each agent sees only what it needs:
- researchers get the overall question as context plus one sub-question,
- the supervisor gets a truncated digest of the findings,
- the writer gets the summaries and the source list, not the raw pages.

This keeps prompts small and cheap, and it limits how far an injected page can spread.

**What I would add next.** Eval harness (citation precision, answer faithfulness via LLM-judge on a fixed question set), OpenTelemetry/LangSmith tracing with per-run token cost, a Redis-backed event bus for multi-instance fan-out, and `Send`-API fan-out so each research branch is its own checkpointed node.
