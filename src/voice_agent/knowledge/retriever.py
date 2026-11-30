"""Policy retrieval for the agent: search plus a confidence decision."""

from __future__ import annotations

import time
from dataclasses import dataclass

from voice_agent.config.settings import RetrievalConfig
from voice_agent.knowledge.chunking import PolicyChunk
from voice_agent.knowledge.index import PolicyIndex
from voice_agent.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[PolicyChunk]
    # False: nothing relevant enough to answer from. The agent says so and
    # offers a human.
    is_confident: bool
    best_dense_score: float | None


class PolicyRetriever:
    def __init__(self, index: PolicyIndex, config: RetrievalConfig) -> None:
        self._index = index
        self._config = config

    async def retrieve(self, tenant_id: str, query: str) -> RetrievalResult:
        started = time.perf_counter()
        outcome = await self._index.search(
            tenant_id,
            query,
            top_k=self._config.top_k,
            prefetch_limit=self._config.prefetch_limit,
        )

        is_confident = (
            outcome.best_dense_score is not None
            and outcome.best_dense_score >= self._config.min_dense_score
        )
        result = RetrievalResult(
            # Low-confidence chunks are withheld so the model cannot answer from
            # loosely related text.
            chunks=[hit.chunk for hit in outcome.hits] if is_confident else [],
            is_confident=is_confident,
            best_dense_score=outcome.best_dense_score,
        )
        logger.info(
            "policy_retrieval",
            tenant_id=tenant_id,
            confident=is_confident,
            best_dense_score=outcome.best_dense_score,
            sections=[hit.chunk.section_title for hit in outcome.hits],
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return result
