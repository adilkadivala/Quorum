"""Timeouts, retries and a small circuit breaker for outbound tool calls."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

T = TypeVar("T")


class ToolError(Exception):
    """A tool failure that is safe to show to the model (no stack trace)."""


class CircuitOpenError(ToolError):
    pass


def is_transient(exc: BaseException) -> bool:
    """Retry network blips, timeouts, 429 and 5xx. Never retry 4xx or bad input."""
    if isinstance(exc, (httpx.TransportError, asyncio.TimeoutError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return False


class CircuitBreaker:
    """Closed -> open after `threshold` consecutive failures -> half-open after `reset_s`."""

    def __init__(self, name: str, threshold: int = 5, reset_s: float = 30.0):
        self.name = name
        self.threshold = threshold
        self.reset_s = reset_s
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if time.monotonic() - self.opened_at >= self.reset_s:
            return "half-open"
        return "open"

    def before_call(self) -> None:
        if self.state == "open":
            raise CircuitOpenError(f"{self.name} is temporarily unavailable (circuit open)")

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = time.monotonic()


async def call_with_resilience(
    fn: Callable[[], Awaitable[T]],
    *,
    timeout_s: float,
    attempts: int = 3,
    breaker: CircuitBreaker | None = None,
) -> T:
    """Run `fn` with a per-attempt timeout, jittered exponential backoff on
    transient errors, and an optional circuit breaker."""
    if breaker:
        breaker.before_call()
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(multiplier=0.5, max=4),
            retry=retry_if_exception(is_transient),
            reraise=True,
        ):
            with attempt:
                result = await asyncio.wait_for(fn(), timeout=timeout_s)
    except Exception:
        if breaker:
            breaker.record_failure()
        raise
    if breaker:
        breaker.record_success()
    return result
