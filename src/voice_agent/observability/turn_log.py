"""Append-only event log for calls: one JSON object per line.

Records turn text, latency breakdowns, tool calls, guardrail blocks, handoffs
and model failovers.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class TurnEvent(StrEnum):
    CALL_STARTED = "call_started"
    CALL_ENDED = "call_ended"
    USER_TURN = "user_turn"
    ASSISTANT_TURN = "assistant_turn"
    LATENCY = "latency"
    TOOL_CALL = "tool_call"
    GUARDRAIL_BLOCK = "guardrail_block"
    HANDOFF = "handoff"
    LLM_FAILOVER = "llm_failover"


class TurnLog:
    """Writes events for one call."""

    def __init__(self, path: Path, *, call_id: str, tenant_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._call_id = call_id
        self._tenant_id = tenant_id

    def write(self, event: TurnEvent, **fields: Any) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "call_id": self._call_id,
            "tenant_id": self._tenant_id,
            "event": event.value,
            **fields,
        }
        # Opened per write so every line survives a crash mid-call; the cost
        # is negligible at a few events per turn.
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
