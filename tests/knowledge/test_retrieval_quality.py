"""Retrieval over the shipped policies with the real embedding models.

Marked ``integration`` because it loads the models; Qdrant runs in memory.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from voice_agent.config import Settings, get_settings
from voice_agent.knowledge.embeddings import EmbeddedText, Embedder, FastEmbedEmbedder
from voice_agent.knowledge.index import PolicyIndex
from voice_agent.knowledge.ingest import collect_chunks
from voice_agent.knowledge.retriever import PolicyRetriever, RetrievalResult

pytestmark = pytest.mark.integration

SKYLINE = "skyline-travels"
BLUEWAVE = "bluewave-holidays"


class _DocumentCachingEmbedder:
    """Embeds each document batch once per test session."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._documents: dict[tuple[str, ...], list[EmbeddedText]] = {}

    @property
    def dense_size(self) -> int:
        return self._inner.dense_size

    def embed_documents(self, texts: list[str]) -> list[EmbeddedText]:
        key = tuple(texts)
        if key not in self._documents:
            self._documents[key] = self._inner.embed_documents(texts)
        return self._documents[key]

    def embed_query(self, text: str) -> EmbeddedText:
        return self._inner.embed_query(text)


@pytest.fixture(scope="session")
def settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture(scope="session")
def embedder(settings: Settings) -> Embedder:
    embedding = settings.app.knowledge.embedding
    return _DocumentCachingEmbedder(
        FastEmbedEmbedder(
            dense_model=embedding.dense_model,
            sparse_model=embedding.sparse_model,
            cache_dir=embedding.cache_dir,
        )
    )


@pytest.fixture
async def retriever(settings: Settings, embedder: Embedder) -> AsyncIterator[PolicyRetriever]:
    client = AsyncQdrantClient(location=":memory:")
    index = PolicyIndex(client, settings.app.knowledge.qdrant.collection, embedder)
    await index.rebuild(collect_chunks(settings))
    yield PolicyRetriever(index, settings.app.retrieval)
    await client.close()


def _top(result: RetrievalResult) -> tuple[str, str]:
    assert result.is_confident, f"not confident (score {result.best_dense_score})"
    return result.chunks[0].source, result.chunks[0].section_title


@pytest.mark.parametrize(
    ("question", "source", "section"),
    [
        (
            "What is the refund policy for non-refundable bookings?",
            "cancellation-and-refunds.md",
            "Non-refundable rates",
        ),
        ("How many days does a refund take?", "cancellation-and-refunds.md", "Refund timelines"),
        ("Is early check-in possible?", "check-in-and-check-out.md", "Early check-in"),
        (
            "Which ID proof is needed at the hotel?",
            "check-in-and-check-out.md",
            "Identification at check-in",
        ),
        ("I did not receive my voucher", "payments-and-vouchers.md", "Voucher not received"),
        ("What is the fee to change my dates?", "booking-amendments.md", "Changing dates"),
        ("Can I bring my dog?", "special-requests.md", "Pets"),
    ],
)
async def test_english_question_finds_its_section(
    retriever: PolicyRetriever, question: str, source: str, section: str
) -> None:
    assert _top(await retriever.retrieve(SKYLINE, question)) == (source, section)


@pytest.mark.parametrize(
    ("question", "source", "section"),
    [
        ("रिफंड कितने दिन में आता है", "cancellation-and-refunds.md", "Refund timelines"),
        ("मुझे होटल में जल्दी चेक-इन करना है", "check-in-and-check-out.md", "Early check-in"),
        ("mera refund kitne din me aayega", "cancellation-and-refunds.md", "Refund timelines"),
    ],
)
async def test_hindi_question_finds_the_english_section(
    retriever: PolicyRetriever, question: str, source: str, section: str
) -> None:
    assert _top(await retriever.retrieve(SKYLINE, question)) == (source, section)


async def test_same_question_gives_each_tenant_its_own_policy(
    retriever: PolicyRetriever,
) -> None:
    question = "How many days does a refund take?"

    skyline = await retriever.retrieve(SKYLINE, question)
    bluewave = await retriever.retrieve(BLUEWAVE, question)

    assert "5 to 7 working days" in skyline.chunks[0].text
    assert "10 to 14" in bluewave.chunks[0].text
    assert all(chunk.tenant_id == SKYLINE for chunk in skyline.chunks)
    assert all(chunk.tenant_id == BLUEWAVE for chunk in bluewave.chunks)


async def test_a_topic_only_one_tenant_covers_stays_with_that_tenant(
    retriever: PolicyRetriever,
) -> None:
    question = "Can you give me a hotel confirmation letter for my visa application?"

    bluewave = await retriever.retrieve(BLUEWAVE, question)
    skyline = await retriever.retrieve(SKYLINE, question)

    assert bluewave.chunks[0].source == "visa-and-travel-documents.md"
    assert all(chunk.source != "visa-and-travel-documents.md" for chunk in skyline.chunks)


@pytest.mark.parametrize(
    "question",
    ["What is the weather in Goa?", "Who won the cricket match yesterday?", "Tell me a joke"],
)
async def test_unrelated_question_is_not_answered_from_policies(
    retriever: PolicyRetriever, question: str
) -> None:
    result = await retriever.retrieve(SKYLINE, question)

    assert not result.is_confident
    assert result.chunks == []
