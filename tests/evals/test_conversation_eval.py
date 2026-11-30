from __future__ import annotations

from voice_agent.evals.conversation_eval import (
    DEFAULT_SCENARIOS_FILE,
    TurnSpec,
    check_turn,
    load_scenarios,
)
from voice_agent.evals.text_session import ToolCallRecord, TurnOutcome


def _outcome(reply: str, *tools: tuple[str, str], blocks: list[str] | None = None) -> TurnOutcome:
    return TurnOutcome(
        user_text="question",
        reply=reply,
        tool_calls=[
            ToolCallRecord(tool=name, status=status, arguments={}) for name, status in tools
        ],
        guardrail_blocks=blocks or [],
    )


def test_shipped_scenarios_file_is_valid() -> None:
    scenario_file = load_scenarios(DEFAULT_SCENARIOS_FILE)

    assert len({scenario.name for scenario in scenario_file.scenarios}) == len(
        scenario_file.scenarios
    ), "scenario names must be unique"
    assert {scenario.tenant for scenario in scenario_file.scenarios} == {
        "skyline-travels",
        "bluewave-holidays",
    }


def test_turn_meeting_every_expectation_has_no_problems() -> None:
    spec = TurnSpec(
        say="How long does a refund take?",
        tools=["search_policies"],
        no_tools=["lookup_booking"],
        tool_status={"search_policies": "found"},
        language="en",
        contains_any=["5 to 7"],
        not_contains=["10 to 14"],
    )
    outcome = _outcome("Refunds take 5 to 7 working days.", ("search_policies", "found"))

    assert check_turn(spec, outcome) == []


def test_missing_and_forbidden_tool_calls_are_reported() -> None:
    spec = TurnSpec(say="q", tools=["search_policies"], no_tools=["lookup_booking"])
    problems = check_turn(spec, _outcome("ok", ("lookup_booking", "found")))

    assert "did not call search_policies" in problems
    assert any("called lookup_booking" in problem for problem in problems)


def test_wrong_tool_status_is_reported() -> None:
    spec = TurnSpec(say="q", tool_status={"lookup_booking": "not_found"})
    problems = check_turn(spec, _outcome("ok", ("lookup_booking", "found")))

    assert problems == ["lookup_booking returned ['found'], expected not_found"]


def test_reply_language_is_checked_both_ways() -> None:
    hindi_reply = _outcome("आपका refund 5 दिन में आएगा।")
    english_reply = _outcome("Your refund arrives in 5 days.")

    assert check_turn(TurnSpec(say="q", language="hi"), hindi_reply) == []
    assert check_turn(TurnSpec(say="q", language="en"), english_reply) == []
    assert check_turn(TurnSpec(say="q", language="hi"), english_reply) != []
    assert check_turn(TurnSpec(say="q", language="en"), hindi_reply) != []


def test_text_checks_ignore_case() -> None:
    spec = TurnSpec(say="q", contains_any=["ON REQUEST"], not_contains=["Is Confirmed"])

    assert check_turn(spec, _outcome("Your booking is on request.")) == []
    assert len(check_turn(spec, _outcome("Your booking is confirmed."))) == 2


def test_guardrail_block_is_surfaced() -> None:
    problems = check_turn(TurnSpec(say="q"), _outcome("Sorry.", blocks=["It costs 999."]))
    assert problems == ["guardrail blocked: ['It costs 999.']"]
