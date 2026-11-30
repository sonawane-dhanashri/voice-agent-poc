"""Escalation to a human support agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class HandoffRequest:
    call_id: str
    tenant_id: str
    reason: str
    # What the human needs to know to continue without asking again.
    summary: str
    # Set once the caller has been verified against a booking in this call.
    booking_reference: str | None


class HandoffSink(Protocol):
    async def submit(self, request: HandoffRequest) -> None: ...


class JsonlHandoffSink:
    """Records escalations to a file, one JSON object per line.

    Stands in for a help-desk ticket and call transfer behind ``HandoffSink``.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path

    async def submit(self, request: HandoffRequest) -> None:
        record = {"timestamp": datetime.now(UTC).isoformat(), **asdict(request)}
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
