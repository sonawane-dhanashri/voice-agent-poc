"""Policy chunk storage and hybrid search in Qdrant."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models

from voice_agent.knowledge.chunking import PolicyChunk
from voice_agent.knowledge.embeddings import EmbeddedText, Embedder
from voice_agent.logging_setup import get_logger

logger = get_logger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
TENANT_FIELD = "tenant_id"

_UPSERT_BATCH_SIZE = 64


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: PolicyChunk
    # Rank-fusion score: orders results within one query, nothing more.
    fusion_score: float


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    hits: list[ScoredChunk]
    # Cosine similarity of the closest chunk, None if the tenant has no chunks.
    # Comparable across queries, so confidence thresholds apply to it.
    best_dense_score: float | None


class PolicyIndex:
    def __init__(self, client: AsyncQdrantClient, collection: str, embedder: Embedder) -> None:
        self._client = client
        self._collection = collection
        self._embedder = embedder

    async def rebuild(self, chunks: list[PolicyChunk]) -> int:
        """Replace the collection's contents with ``chunks``.

        Drop-and-recreate guarantees that deleted or edited text cannot linger,
        at the cost of a brief window with an empty index. A live system would
        build a new collection and switch an alias.
        """
        if await self._client.collection_exists(self._collection):
            await self._client.delete_collection(self._collection)

        await self._client.create_collection(
            self._collection,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=self._embedder.dense_size, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                # IDF weighting makes BM25 favour rare, informative words.
                SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        # Every search filters on tenant; is_tenant lets Qdrant co-locate each
        # tenant's vectors on disk.
        await self._client.create_payload_index(
            self._collection,
            field_name=TENANT_FIELD,
            field_schema=models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD, is_tenant=True
            ),
        )

        for start in range(0, len(chunks), _UPSERT_BATCH_SIZE):
            batch = chunks[start : start + _UPSERT_BATCH_SIZE]
            embedded = await asyncio.to_thread(
                self._embedder.embed_documents, [chunk.embedding_text for chunk in batch]
            )
            await self._client.upsert(
                self._collection,
                points=[
                    _to_point(chunk, vectors)
                    for chunk, vectors in zip(batch, embedded, strict=True)
                ],
                wait=True,
            )
        logger.info("policy_index_rebuilt", collection=self._collection, chunks=len(chunks))
        return len(chunks)

    async def search(
        self, tenant_id: str, query: str, *, top_k: int, prefetch_limit: int
    ) -> SearchOutcome:
        """Hybrid search restricted to one tenant.

        Dense and sparse results are merged with reciprocal rank fusion, which
        uses positions and so needs no score calibration between the two.
        """
        # Embedding is CPU-bound; keep it off the event loop that carries audio.
        embedded = await asyncio.to_thread(self._embedder.embed_query, query)
        sparse_query = models.SparseVector(
            indices=embedded.sparse.indices, values=embedded.sparse.values
        )
        tenant_filter = models.Filter(
            must=[models.FieldCondition(key=TENANT_FIELD, match=models.MatchValue(value=tenant_id))]
        )

        # The tenant filter is repeated on each prefetch: a filter on the outer
        # query alone does not constrain what the prefetches read.
        hybrid = models.QueryRequest(
            prefetch=[
                models.Prefetch(
                    query=embedded.dense,
                    using=DENSE_VECTOR,
                    filter=tenant_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=SPARSE_VECTOR,
                    filter=tenant_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            filter=tenant_filter,
            limit=top_k,
            with_payload=True,
        )
        best_dense = models.QueryRequest(
            query=embedded.dense,
            using=DENSE_VECTOR,
            filter=tenant_filter,
            limit=1,
            with_payload=False,
        )

        # One round trip for both queries.
        hybrid_response, dense_response = await self._client.query_batch_points(
            self._collection, requests=[hybrid, best_dense]
        )

        hits = [
            ScoredChunk(chunk=_from_payload(str(point.id), point.payload), fusion_score=point.score)
            for point in hybrid_response.points
        ]
        best_dense_score = dense_response.points[0].score if dense_response.points else None
        return SearchOutcome(hits=hits, best_dense_score=best_dense_score)


def _to_point(chunk: PolicyChunk, vectors: EmbeddedText) -> models.PointStruct:
    return models.PointStruct(
        id=chunk.chunk_id,
        vector={
            DENSE_VECTOR: vectors.dense,
            SPARSE_VECTOR: models.SparseVector(
                indices=vectors.sparse.indices, values=vectors.sparse.values
            ),
        },
        payload={
            TENANT_FIELD: chunk.tenant_id,
            "document_title": chunk.document_title,
            "section_title": chunk.section_title,
            "text": chunk.text,
            "source": chunk.source,
        },
    )


def _from_payload(chunk_id: str, payload: dict[str, object] | None) -> PolicyChunk:
    if payload is None:
        raise ValueError(f"Chunk {chunk_id} was returned without a payload")
    return PolicyChunk(
        chunk_id=chunk_id,
        tenant_id=str(payload[TENANT_FIELD]),
        document_title=str(payload["document_title"]),
        section_title=str(payload["section_title"]),
        text=str(payload["text"]),
        source=str(payload["source"]),
    )
