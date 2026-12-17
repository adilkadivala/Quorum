"""Model factory. One place decides which Claude model plays which role."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel

from app.config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Models:
    supervisor: BaseChatModel
    planner: BaseChatModel
    researcher: BaseChatModel
    analyst: BaseChatModel
    writer: BaseChatModel


def _claude(model: str, settings: Settings, *, effort: str, max_tokens: int) -> ChatAnthropic:
    kwargs: dict = {}
    # Sonnet 5.5 supports server-side refusal fallback; Haiku does not.
    if settings.enable_refusal_fallback and model.startswith("claude-sonnet-5-5"):
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["model_kwargs"] = {"fallbacks": "default"}
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        max_tokens=max_tokens,
        effort=effort,
        # adaptive thinking is the default on Sonnet/Haiku 5.5; effort bounds it
        thinking={"type": "adaptive"},
        max_retries=settings.llm_max_retries,
        default_request_timeout=settings.llm_timeout_s,
        **kwargs,
    )


def build_models(settings: Settings) -> Models:
    return Models(
        supervisor=_claude(settings.supervisor_model, settings, effort="low", max_tokens=4000),
        planner=_claude(settings.worker_model, settings, effort="low", max_tokens=4000),
        researcher=_claude(settings.worker_model, settings, effort="low", max_tokens=8000),
        analyst=_claude(settings.worker_model, settings, effort="medium", max_tokens=8000),
        writer=_claude(settings.writer_model, settings, effort="medium", max_tokens=16000),
    )
