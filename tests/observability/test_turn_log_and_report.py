from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_agent.observability.latency_report import (
    TOTAL_STAGE,
    format_report,
    load_latency_events,
    percentile,
    split_outliers,
    summarise,
)
from voice_agent.observability.turn_log import TurnEvent, TurnLog


def _latency_line(total: float, **stages: float) -> str:
    return json.dumps(
        {
            "event": "latency",
            "total_seconds": total,
            "stages": [{"label": label, "seconds": secs} for label, secs in stages.items()],
        }
    )


def test_turn_log_appends_one_json_line_per_event(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "turns.jsonl"
    log = TurnLog(path, call_id="call-1", tenant_id="acme")

    log.write(TurnEvent.USER_TURN, text="नमस्ते")
    log.write(TurnEvent.TOOL_CALL, tool="lookup_booking", duration_ms=12.5)

    first, second = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    assert (first["event"], first["call_id"], first["tenant_id"]) == ("user_turn", "call-1", "acme")
    assert first["text"] == "नमस्ते"
    assert second["tool"] == "lookup_booking"
    assert "timestamp" in second


def test_turn_log_keeps_hindi_readable_in_the_file(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    TurnLog(path, call_id="c", tenant_id="t").write(TurnEvent.USER_TURN, text="नमस्ते")
    assert "नमस्ते" in path.read_text(encoding="utf-8")


def test_percentile_returns_an_observed_value() -> None:
    values = [100.0, 200.0, 300.0, 400.0, 1000.0]
    assert percentile(values, 0.95) == 1000.0
    assert percentile(values, 0.5) == 300.0
    assert percentile([42.0], 0.95) == 42.0


def test_percentile_of_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        percentile([], 0.5)


def test_only_latency_events_are_loaded() -> None:
    lines = [
        json.dumps({"event": "user_turn", "text": "hi"}),
        "",
        _latency_line(0.9, llm=0.4),
    ]
    assert len(load_latency_events(lines)) == 1


def test_summary_reports_total_first_then_slowest_stage() -> None:
    events = load_latency_events(
        [
            _latency_line(0.8, **{"LLM inference": 0.4, "speech synthesis": 0.2}),
            _latency_line(1.2, **{"LLM inference": 0.6, "speech synthesis": 0.3}),
        ]
    )

    summaries = summarise(events)

    assert [summary.stage for summary in summaries] == [
        TOTAL_STAGE,
        "LLM inference",
        "speech synthesis",
    ]
    total = summaries[0]
    assert (total.count, total.p50_ms, total.max_ms) == (2, 1000.0, 1200.0)


def test_report_for_no_data_says_so() -> None:
    assert "No latency events" in format_report(summarise([]))


def test_report_is_a_readable_table() -> None:
    report = format_report(summarise(load_latency_events([_latency_line(0.9, llm=0.4)])))
    assert "p50 ms" in report and "llm" in report and "900" in report


def test_entries_spanning_an_unanswered_turn_are_left_out() -> None:
    events = load_latency_events([_latency_line(1.2), _latency_line(91.7), _latency_line(2.0)])

    kept, excluded = split_outliers(events, max_seconds=20.0)

    assert [event["total_seconds"] for event in kept] == [1.2, 2.0]
    assert excluded == 1
