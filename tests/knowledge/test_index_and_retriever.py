from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from tests.conftest import TENANT_A, TENANT_B
from tests.knowledge.fakes import FakeEmbedder
from voice_agent.config.settings import RetrievalConfig
from voice_agent.knowledge.chunking import PolicyChunk, chunk_document
from voice_agent.knowledge.index import PolicyIndex
from voice_agent.knowledge.retriever import PolicyRetriever

COLLECTION = "test_policy_chunks"

TENANT_A_POLICY = """# Cancellation Policy

## Refund timelines

Card refunds reach the traveller within five to seven working days.

## Pets

Most partner hotels do not allow pets.
"""

TENANT_B_POLICY = """# Cancellation Policy

## Refund timelines

Card refunds reach the traveller within ten to fourteen working days.
"""


def _chunks() -> list[PolicyChunk]:
    return [
        *chunk_document(TENANT_A_POLICY, tenant_id=TENANT_A, source="a.md", max_chars=1000),
        *chunk_document(TENANT_B_POLICY, tenant_id=TENANT_B, source="b.md", max_chars=1000),
    ]


@pytest.fixture
async def index() -> AsyncIterator[PolicyIndex]:
    client = AsyncQdrantClient(location=":memory:")
    policy_index = PolicyIndex(client, COLLECTION, FakeEmbedder())
    await policy_index.rebuild(_chunks())
    yield policy_index
    await client.close()


def _retriever(index: PolicyIndex, min_dense_score: float = 0.2) -> PolicyRetriever:
    return PolicyRetriever(
        index, RetrievalConfig(top_k=3, prefetch_limit=10, min_dense_score=min_dense_score)
    )


async def test_search_returns_the_matching_section_first(index: PolicyIndex) -> None:
    outcome = await index.search(TENANT_A, "card refunds working days", top_k=3, prefetch_limit=10)

    assert outcome.hits[0].chunk.section_title == "Refund timelines"
    assert outcome.best_dense_score is not None and outcome.best_dense_score > 0.3


async def test_search_never_returns_another_tenants_chunks(index: PolicyIndex) -> None:
    """Both tenants have a near-identical section; each must see only its own."""
    query = "card refunds reach the traveller within working days"

    for tenant, expected, forbidden in [
        (TENANT_A, "five to seven", "ten to fourteen"),
        (TENANT_B, "ten to fourteen", "five to seven"),
    ]:
        outcome = await index.search(tenant, query, top_k=10, prefetch_limit=10)

        assert outcome.hits, f"no results for {tenant}"
        assert all(hit.chunk.tenant_id == tenant for hit in outcome.hits)
        assert expected in outcome.hits[0].chunk.text
        assert all(forbidden not in hit.chunk.text for hit in outcome.hits)


async def test_tenant_only_content_is_invisible_to_the_other_tenant(index: PolicyIndex) -> None:
    outcome = await index.search(TENANT_B, "hotels allow pets", top_k=10, prefetch_limit=10)
    assert all("pets" not in hit.chunk.text.lower() for hit in outcome.hits)


async def test_unknown_tenant_gets_nothing(index: PolicyIndex) -> None:
    outcome = await index.search("no-such-tenant", "refunds", top_k=3, prefetch_limit=10)

    assert outcome.hits == []
    assert outcome.best_dense_score is None


async def test_rebuild_replaces_previous_content(index: PolicyIndex) -> None:
    replacement = chunk_document(
        "# New\n\n## Baggage\n\nTwo bags are allowed.\n",
        tenant_id=TENANT_A,
        source="new.md",
        max_chars=1000,
    )

    await index.rebuild(replacement)
    outcome = await index.search(TENANT_A, "card refunds", top_k=10, prefetch_limit=10)

    assert [hit.chunk.section_title for hit in outcome.hits] == ["Baggage"]


async def test_retriever_is_confident_for_a_relevant_question(index: PolicyIndex) -> None:
    result = await _retriever(index).retrieve(TENANT_A, "card refunds working days")

    assert result.is_confident
    assert result.chunks[0].section_title == "Refund timelines"


async def test_retriever_withholds_chunks_when_nothing_is_relevant(index: PolicyIndex) -> None:
    result = await _retriever(index).retrieve(TENANT_A, "helicopter parking availability")

    assert not result.is_confident
    assert result.chunks == []


async def test_retriever_is_not_confident_for_a_tenant_with_no_documents(
    index: PolicyIndex,
) -> None:
    result = await _retriever(index).retrieve("no-such-tenant", "card refunds")

    assert not result.is_confident
    assert result.best_dense_score is None


async def test_threshold_decides_confidence(index: PolicyIndex) -> None:
    query = "card refunds working days"

    assert (await _retriever(index, min_dense_score=0.1).retrieve(TENANT_A, query)).is_confident
    assert not (
        await _retriever(index, min_dense_score=0.99).retrieve(TENANT_A, query)
    ).is_confident
