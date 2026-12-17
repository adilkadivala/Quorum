"""Runtime settings, read from environment variables (and an optional .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Models -----------------------------------------------------------
    anthropic_api_key: str | None = None
    supervisor_model: str = "claude-sonnet-5-5"
    writer_model: str = "claude-sonnet-5-5"
    worker_model: str = "claude-haiku-5-5"
    # Server-side refusal fallback (Sonnet 5.5 supports `fallbacks: "default"`).
    enable_refusal_fallback: bool = True
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3

    # --- Tools ------------------------------------------------------------
    # Anthropic-hosted web search (server tool). If off, the researcher falls
    # back to the MCP `wikipedia_search` + `fetch_url` tools only.
    enable_web_search: bool = True
    web_search_max_uses: int = 3
    # Anthropic-hosted sandboxed code execution for the analyst (extra cost).
    enable_code_execution: bool = False
    tool_timeout_s: float = 30.0

    # --- Graph limits -----------------------------------------------------
    max_supervisor_steps: int = 8
    max_sub_questions: int = 4
    max_research_rounds: int = 2
    max_react_iterations: int = 5
    research_concurrency: int = 3
    run_timeout_s: float = 420.0

    # --- Persistence ------------------------------------------------------
    # postgres://... uses AsyncPostgresSaver; anything else is a SQLite path.
    database_url: str = "data/checkpoints.sqlite"

    # --- Abuse / cost guards for the public demo --------------------------
    access_token: str | None = None  # if set, POST /research needs it
    rate_limit_per_hour: int = 5  # runs per client IP per hour
    daily_run_cap: int = 100  # runs per process per UTC day
    max_concurrent_runs: int = 3
    max_question_chars: int = 500

    # --- MCP over HTTP ----------------------------------------------------
    # If set, the MCP server is also mounted at /mcp (streamable HTTP) and
    # requires `Authorization: Bearer <token>`.
    mcp_http_token: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
