"""Custom trace events emitted from inside nodes (stream_mode="custom")."""

from __future__ import annotations

import time
from typing import Any

from langgraph.config import get_stream_writer


def emit(event_type: str, **data: Any) -> None:
    """Send a trace event to the SSE stream. No-op outside a streaming run."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer({"type": event_type, "ts": time.time(), **data})
