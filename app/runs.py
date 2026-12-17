"""Run manager: executes graph runs in the background, fans their events out to
SSE subscribers, and enforces the demo's cost guards."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from app.config import Settings
from app.graph.react import message_text

log = logging.getLogger(__name__)


class LimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int = 60):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class RunRecord:
    id: str
    question: str
    status: str = "running"  # running | completed | failed
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    events: list[dict] = field(default_factory=list)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task | None = None

    @property
    def done(self) -> bool:
        return self.status != "running"


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def summarize_update(node: str, delta: dict | None) -> dict:
    delta = delta or {}
    if node == "supervisor":
        return {"next": delta.get("next"), "step": delta.get("steps")}
    if node == "planner":
        return {"sub_questions": len(delta.get("plan", []))}
    if node == "researcher":
        fs = delta.get("findings", [])
        return {"findings": len(fs), "errors": sum(1 for f in fs if f.error)}
    if node == "analyst":
        return {"chars": len(delta.get("analysis") or "")}
    if node == "writer":
        return {"chars": len(delta.get("report") or ""), "sources": len(delta.get("sources", []))}
    return {}


class RunManager:
    def __init__(self, graph, settings: Settings):
        self.graph = graph
        self.settings = settings
        self.runs: dict[str, RunRecord] = {}
        self._ip_hits: dict[str, deque[float]] = defaultdict(deque)
        self._day = datetime.now(timezone.utc).date()
        self._day_count = 0

    # ------------------------------------------------------------ limits
    def check_limits(self, client_ip: str) -> None:
        s = self.settings
        now = time.time()
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day, self._day_count = today, 0
        if self._day_count >= s.daily_run_cap:
            raise LimitExceeded("Daily run cap reached for this demo. Try again tomorrow.", 3600)
        running = sum(1 for r in self.runs.values() if not r.done)
        if running >= s.max_concurrent_runs:
            raise LimitExceeded("Too many runs in progress. Try again in a minute.", 30)
        hits = self._ip_hits[client_ip]
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= s.rate_limit_per_hour:
            raise LimitExceeded(f"Rate limit: {s.rate_limit_per_hour} runs per hour per client.", int(3600 - (now - hits[0])) + 1)
        hits.append(now)
        self._day_count += 1

    # ------------------------------------------------------------ runs
    def start(self, question: str) -> RunRecord:
        rec = RunRecord(id=uuid.uuid4().hex, question=question)
        self.runs[rec.id] = rec
        rec.task = asyncio.create_task(self._execute(rec))
        return rec

    async def _add(self, rec: RunRecord, event: dict) -> None:
        event.setdefault("ts", time.time())
        async with rec.cond:
            rec.events.append(event)
            rec.cond.notify_all()

    async def _execute(self, rec: RunRecord) -> None:
        config = {"configurable": {"thread_id": rec.id}, "recursion_limit": 50}
        await self._add(rec, {"type": "run_started", "run_id": rec.id, "question": rec.question})
        try:
            async with asyncio.timeout(self.settings.run_timeout_s):
                async for mode, chunk in self.graph.astream(
                    {"question": rec.question}, config, stream_mode=["updates", "custom", "messages"]
                ):
                    if mode == "custom":
                        await self._add(rec, dict(chunk))
                    elif mode == "updates":
                        for node, delta in chunk.items():
                            await self._add(rec, {"type": "node_end", "node": node, **summarize_update(node, delta)})
                    elif mode == "messages":
                        msg, meta = chunk
                        if meta.get("langgraph_node") == "writer":
                            text = message_text(msg.content)
                            if text:
                                await self._add(rec, {"type": "token", "text": text})
            state = await self.graph.aget_state(config)
            values = state.values
            await self._add(
                rec,
                {"type": "report", "report": values.get("report"), "sources": _jsonable(values.get("sources", []))},
            )
            rec.status = "completed"
        except TimeoutError:
            rec.status, rec.error = "failed", f"run exceeded {self.settings.run_timeout_s:.0f}s"
        except Exception as exc:
            log.exception("run %s failed", rec.id)
            rec.status, rec.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            rec.finished_at = time.time()
            if rec.error:
                await self._add(rec, {"type": "error", "message": rec.error})
            await self._add(rec, {"type": "done", "status": rec.status, "run_id": rec.id})

    async def subscribe(self, run_id: str) -> AsyncIterator[dict]:
        """Replay a run's events so far, then follow it live until it ends."""
        rec = self.runs[run_id]
        idx = 0
        while True:
            async with rec.cond:
                await rec.cond.wait_for(lambda: len(rec.events) > idx or rec.done)
                batch = rec.events[idx:]
                idx = len(rec.events)
            for event in batch:
                yield event
            if rec.done and idx >= len(rec.events):
                return

    async def describe(self, run_id: str) -> dict | None:
        rec = self.runs.get(run_id)
        state = await self.graph.aget_state({"configurable": {"thread_id": run_id}})
        values = state.values or {}
        if rec is None and not values:
            return None
        if rec is not None:
            status = rec.status
        else:  # run from before a restart: derive status from the checkpoint
            status = "completed" if values.get("report") else "incomplete"
        return {
            "run_id": run_id,
            "status": status,
            "question": values.get("question") or (rec.question if rec else None),
            "error": rec.error if rec else None,
            "created_at": rec.created_at if rec else None,
            "finished_at": rec.finished_at if rec else None,
            "plan": _jsonable(values.get("plan", [])),
            "findings": _jsonable(values.get("findings", [])),
            "analysis": values.get("analysis"),
            "report": values.get("report"),
            "sources": _jsonable(values.get("sources", [])),
            "route_log": values.get("route_log", []),
            "errors": values.get("errors", []),
            "steps": values.get("steps", 0),
            "trace": [e for e in rec.events if e.get("type") != "token"] if rec else [],
        }
