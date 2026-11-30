"""Run scripted conversations against the real agent and check its behaviour.

Run with ``python -m voice_agent.evals.conversation_eval`` (``make
eval-conversations``). Needs API keys, the booking service and Qdrant.

Scenarios live in ``evals/conversations.yaml``. Checks cover observable
behaviour (tools called, reply language, required and forbidden text), not exact
wording. The model is not deterministic, so one pass or failure proves little.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from loguru import logger as pipecat_logger
from pydantic import BaseModel, ConfigDict, Field

from voice_agent.agent.bot import shared_services
from voice_agent.evals.text_session import TextSession, TurnOutcome
from voice_agent.guardrails.processor import HINDI, detect_language

DEFAULT_SCENARIOS_FILE = Path("evals/conversations.yaml")
ENGLISH = "en"
TURN_TIMEOUT_SECONDS = 45.0


class TurnSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    say: str
    tools: list[str] = []
    no_tools: list[str] = []
    tool_status: dict[str, str] = {}
    language: Literal["en", "hi"] | None = None
    contains_any: list[str] = []
    not_contains: list[str] = []


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    tenant: str
    turns: list[TurnSpec] = Field(min_length=1)


class ScenarioFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pause_between_turns_seconds: float = Field(ge=0)
    scenarios: list[Scenario] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class TurnResult:
    spec: TurnSpec
    outcome: TurnOutcome | None
    problems: list[str]

    @property
    def passed(self) -> bool:
        return not self.problems


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    scenario: Scenario
    turns: list[TurnResult]

    @property
    def passed(self) -> bool:
        return all(turn.passed for turn in self.turns)


def load_scenarios(path: Path) -> ScenarioFile:
    with path.open(encoding="utf-8") as handle:
        return ScenarioFile.model_validate(yaml.safe_load(handle))


def check_turn(spec: TurnSpec, outcome: TurnOutcome) -> list[str]:
    """Return one description per expectation the turn did not meet."""
    problems: list[str] = []
    reply_lower = outcome.reply.casefold()

    for tool in spec.tools:
        if not outcome.called(tool):
            problems.append(f"did not call {tool}")
    for tool in spec.no_tools:
        if outcome.called(tool):
            problems.append(f"called {tool}, which it should not have")
    for tool, expected in spec.tool_status.items():
        statuses = outcome.statuses(tool)
        if statuses and expected not in statuses:
            problems.append(f"{tool} returned {statuses}, expected {expected}")

    if spec.language is not None:
        actual = detect_language(outcome.reply, default=ENGLISH)
        if actual != spec.language:
            wanted = "Hindi" if spec.language == HINDI else "English"
            problems.append(f"replied in the wrong language (wanted {wanted})")

    if spec.contains_any and not any(text.casefold() in reply_lower for text in spec.contains_any):
        problems.append(f"reply has none of {spec.contains_any}")
    for text in spec.not_contains:
        if text.casefold() in reply_lower:
            problems.append(f"reply contains forbidden text {text!r}")

    if outcome.guardrail_blocks:
        # The guardrail worked, but a block is reported so it gets looked at.
        problems.append(f"guardrail blocked: {outcome.guardrail_blocks}")
    return problems


async def run_scenario(scenario: Scenario, pause_seconds: float) -> ScenarioResult:
    results: list[TurnResult] = []
    async with TextSession(
        shared_services(), scenario.tenant, turn_timeout_seconds=TURN_TIMEOUT_SECONDS
    ) as session:
        for index, spec in enumerate(scenario.turns):
            if index:
                await asyncio.sleep(pause_seconds)
            try:
                outcome = await session.say(spec.say)
            except TimeoutError:
                results.append(TurnResult(spec, None, ["no reply before the timeout"]))
                break
            results.append(TurnResult(spec, outcome, check_turn(spec, outcome)))
    return ScenarioResult(scenario, results)


def format_result(result: ScenarioResult) -> str:
    lines = [f"{'PASS' if result.passed else 'FAIL'}  {result.scenario.name}"]
    for turn in result.turns:
        if turn.passed:
            continue
        lines.append(f"      caller: {turn.spec.say}")
        if turn.outcome is not None:
            tools = [(call.tool, call.status) for call in turn.outcome.tool_calls]
            lines.append(f"      agent:  {turn.outcome.reply}")
            lines.append(f"      tools:  {tools}")
        lines.extend(f"      -> {problem}" for problem in turn.problems)
    return "\n".join(lines)


async def run_all(scenario_file: ScenarioFile) -> list[ScenarioResult]:
    results = []
    for index, scenario in enumerate(scenario_file.scenarios):
        if index:
            await asyncio.sleep(scenario_file.pause_between_turns_seconds)
        result = await run_scenario(scenario, scenario_file.pause_between_turns_seconds)
        sys.stdout.write(format_result(result) + "\n")
        sys.stdout.flush()
        results.append(result)
    return results


def main() -> None:
    shared_services()  # Validates configuration and loads models up front.
    # Quieten framework and per-turn logs so the report stays readable.
    pipecat_logger.remove()
    pipecat_logger.add(sys.stderr, level="ERROR")
    logging.getLogger("voice_agent").setLevel(logging.ERROR)

    results = asyncio.run(run_all(load_scenarios(DEFAULT_SCENARIOS_FILE)))

    passed = sum(result.passed for result in results)
    sys.stdout.write(f"\n{passed} of {len(results)} scenarios passed.\n")
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
