"""Summarise response latency from the turn log.

Run with ``python -m voice_agent.observability.latency_report``. Prints median
and 95th percentile of time-to-first-audio and of each stage.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from voice_agent.config import get_settings
from voice_agent.observability.turn_log import TurnEvent

TOTAL_STAGE = "TOTAL (caller stops -> agent audio)"


@dataclass(frozen=True, slots=True)
class StageSummary:
    stage: str
    count: int
    p50_ms: float
    p95_ms: float
    max_ms: float


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile: always an observed value, even with few samples."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def load_latency_events(lines: Iterable[str]) -> list[dict[str, object]]:
    events = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get("event") == TurnEvent.LATENCY.value:
            events.append(record)
    return events


def split_outliers(
    events: list[dict[str, object]], max_seconds: float
) -> tuple[list[dict[str, object]], int]:
    """Drop measurements that span an unanswered turn; return the rest and the drop count."""
    kept = [
        event
        for event in events
        if isinstance(total := event.get("total_seconds"), int | float) and total <= max_seconds
    ]
    return kept, len(events) - len(kept)


def summarise(events: list[dict[str, object]]) -> list[StageSummary]:
    by_stage: dict[str, list[float]] = defaultdict(list)
    for event in events:
        total = event.get("total_seconds")
        if isinstance(total, int | float):
            by_stage[TOTAL_STAGE].append(float(total) * 1000)
        stages = event.get("stages")
        if isinstance(stages, list):
            for stage in stages:
                by_stage[str(stage["label"])].append(float(stage["seconds"]) * 1000)

    summaries = [
        StageSummary(
            stage=stage,
            count=len(values),
            p50_ms=statistics.median(values),
            p95_ms=percentile(values, 0.95),
            max_ms=max(values),
        )
        for stage, values in by_stage.items()
    ]
    # Total first, then the slowest stages.
    return sorted(summaries, key=lambda s: (s.stage != TOTAL_STAGE, -s.p50_ms))


def format_report(summaries: list[StageSummary]) -> str:
    if not summaries:
        return "No latency events recorded yet. Make a call first."
    width = max(len(summary.stage) for summary in summaries)
    lines = [f"{'stage':<{width}}  turns   p50 ms   p95 ms   max ms"]
    lines += [
        f"{s.stage:<{width}}  {s.count:>5}  {s.p50_ms:>7.0f}  {s.p95_ms:>7.0f}  {s.max_ms:>7.0f}"
        for s in summaries
    ]
    return "\n".join(lines)


def main() -> None:
    observability = get_settings().app.observability
    log_file: Path = observability.turn_log_file
    if not log_file.is_file():
        sys.stdout.write(f"No turn log at {log_file}. Make a call first.\n")
        return
    with log_file.open(encoding="utf-8") as handle:
        events = load_latency_events(handle)
    events, excluded = split_outliers(events, observability.latency_report_max_seconds)
    sys.stdout.write(format_report(summarise(events)) + "\n")
    if excluded:
        sys.stdout.write(
            f"\n{excluded} entries over {observability.latency_report_max_seconds:.0f} s left out: "
            "they span a caller turn that got no reply, not a slow reply.\n"
        )


if __name__ == "__main__":
    main()
