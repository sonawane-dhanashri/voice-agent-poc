"""Measure policy retrieval against the gold set.

Run with ``python -m voice_agent.evals.retrieval_eval`` (or ``make eval``).
Needs no API key or running service: policies are indexed into an in-memory
Qdrant with the real embedding models. Reports hit@1, hit@k and refusal accuracy
per language, and exits non-zero below the thresholds in the gold file.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import AsyncQdrantClient

from voice_agent.config import Settings, get_settings
from voice_agent.knowledge.embeddings import FastEmbedEmbedder
from voice_agent.knowledge.index import PolicyIndex
from voice_agent.knowledge.ingest import collect_chunks
from voice_agent.knowledge.retriever import PolicyRetriever, RetrievalResult
from voice_agent.logging_setup import configure_logging

DEFAULT_GOLD_FILE = Path("evals/retrieval_gold.yaml")
NO_ANSWER = "no_answer"
ALL_LANGUAGES = "all"


class GoldCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant: str
    language: Literal["en", "hi", "hinglish"]
    question: str
    source: str | None = None
    section: str | None = None
    expect: Literal["no_answer"] | None = None

    @model_validator(mode="after")
    def _has_exactly_one_expectation(self) -> GoldCase:
        names_a_section = self.source is not None and self.section is not None
        if names_a_section == (self.expect == NO_ANSWER):
            raise ValueError(
                f"{self.question!r}: give either source and section, or expect: no_answer"
            )
        return self

    @property
    def expects_answer(self) -> bool:
        return self.expect != NO_ANSWER


class Thresholds(BaseModel):
    """Minimum acceptable scores, as fractions."""

    model_config = ConfigDict(extra="forbid")

    hit_at_1: float = Field(ge=0, le=1)
    hit_at_k: float = Field(ge=0, le=1)
    refusal_accuracy: float = Field(ge=0, le=1)


class GoldSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thresholds: Thresholds
    cases: list[GoldCase] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    case: GoldCase
    hit_at_1: bool
    hit_at_k: bool
    refused: bool
    best_dense_score: float | None
    top_section: str | None


@dataclass(frozen=True, slots=True)
class Scores:
    answerable: int
    hit_at_1: float
    hit_at_k: float
    unanswerable: int
    refusal_accuracy: float | None


def load_gold_set(path: Path) -> GoldSet:
    with path.open(encoding="utf-8") as handle:
        return GoldSet.model_validate(yaml.safe_load(handle))


def judge(case: GoldCase, result: RetrievalResult) -> CaseOutcome:
    matches = [
        chunk.source == case.source and chunk.section_title == case.section
        for chunk in result.chunks
    ]
    return CaseOutcome(
        case=case,
        hit_at_1=bool(matches) and matches[0],
        hit_at_k=any(matches),
        refused=not result.is_confident,
        best_dense_score=result.best_dense_score,
        top_section=result.chunks[0].section_title if result.chunks else None,
    )


def score(outcomes: list[CaseOutcome]) -> Scores:
    answerable = [o for o in outcomes if o.case.expects_answer]
    unanswerable = [o for o in outcomes if not o.case.expects_answer]

    def rate(hits: int, total: int) -> float:
        return hits / total if total else 0.0

    return Scores(
        answerable=len(answerable),
        hit_at_1=rate(sum(o.hit_at_1 for o in answerable), len(answerable)),
        hit_at_k=rate(sum(o.hit_at_k for o in answerable), len(answerable)),
        unanswerable=len(unanswerable),
        refusal_accuracy=(
            rate(sum(o.refused for o in unanswerable), len(unanswerable)) if unanswerable else None
        ),
    )


def scores_by_language(outcomes: list[CaseOutcome]) -> dict[str, Scores]:
    grouped: dict[str, list[CaseOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[outcome.case.language].append(outcome)
    result = {language: score(group) for language, group in sorted(grouped.items())}
    result[ALL_LANGUAGES] = score(outcomes)
    return result


def failures(outcomes: list[CaseOutcome]) -> list[CaseOutcome]:
    return [
        o
        for o in outcomes
        if (o.case.expects_answer and not o.hit_at_k)
        or (not o.case.expects_answer and not o.refused)
    ]


def threshold_breaches(overall: Scores, thresholds: Thresholds) -> list[str]:
    breaches = []
    if overall.hit_at_1 < thresholds.hit_at_1:
        breaches.append(f"hit@1 {overall.hit_at_1:.0%} is below {thresholds.hit_at_1:.0%}")
    if overall.hit_at_k < thresholds.hit_at_k:
        breaches.append(f"hit@k {overall.hit_at_k:.0%} is below {thresholds.hit_at_k:.0%}")
    if (
        overall.refusal_accuracy is not None
        and overall.refusal_accuracy < thresholds.refusal_accuracy
    ):
        breaches.append(
            f"refusal accuracy {overall.refusal_accuracy:.0%} is below "
            f"{thresholds.refusal_accuracy:.0%}"
        )
    return breaches


def format_report(outcomes: list[CaseOutcome], top_k: int) -> str:
    lines = [f"{'language':<10} {'cases':>5}  {'hit@1':>6}  {f'hit@{top_k}':>6}  {'refusals':>12}"]
    for language, s in scores_by_language(outcomes).items():
        refusals = (
            f"{s.refusal_accuracy:.0%} of {s.unanswerable}"
            if s.refusal_accuracy is not None
            else "-"
        )
        lines.append(
            f"{language:<10} {s.answerable:>5}  {s.hit_at_1:>6.0%}  {s.hit_at_k:>6.0%}  "
            f"{refusals:>12}"
        )

    failed = failures(outcomes)
    if failed:
        lines.append("")
        lines.append("Failures:")
        for o in failed:
            score_text = "n/a" if o.best_dense_score is None else f"{o.best_dense_score:.2f}"
            if o.case.expects_answer:
                detail = f"wanted '{o.case.section}', got '{o.top_section}'"
            else:
                detail = f"should have refused, returned '{o.top_section}'"
            lines.append(
                f"  [{o.case.tenant}/{o.case.language}] {o.case.question}\n"
                f"      {detail} (score {score_text})"
            )
    return "\n".join(lines)


async def evaluate(settings: Settings, gold: GoldSet) -> list[CaseOutcome]:
    embedding = settings.app.knowledge.embedding
    embedder = FastEmbedEmbedder(
        dense_model=embedding.dense_model,
        sparse_model=embedding.sparse_model,
        cache_dir=embedding.cache_dir,
    )
    client = AsyncQdrantClient(location=":memory:")
    try:
        index = PolicyIndex(client, settings.app.knowledge.qdrant.collection, embedder)
        await index.rebuild(collect_chunks(settings))
        retriever = PolicyRetriever(index, settings.app.retrieval)
        return [
            judge(case, await retriever.retrieve(case.tenant, case.question)) for case in gold.cases
        ]
    finally:
        await client.close()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.app.logging)
    # Quieten per-query log lines so the report stays readable.
    logging.getLogger("voice_agent").setLevel(logging.WARNING)
    gold = load_gold_set(DEFAULT_GOLD_FILE)
    outcomes = asyncio.run(evaluate(settings, gold))

    sys.stdout.write(format_report(outcomes, settings.app.retrieval.top_k) + "\n")

    breaches = threshold_breaches(score(outcomes), gold.thresholds)
    if breaches:
        sys.stdout.write("\nFAILED: " + "; ".join(breaches) + "\n")
        sys.exit(1)
    sys.stdout.write("\nPASSED: all scores meet the thresholds in the gold file.\n")


if __name__ == "__main__":
    main()
