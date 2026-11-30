"""Build the knowledge components from configuration."""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient

from voice_agent.config.settings import KnowledgeConfig
from voice_agent.knowledge.embeddings import FastEmbedEmbedder
from voice_agent.knowledge.index import PolicyIndex


def build_qdrant_client(config: KnowledgeConfig) -> AsyncQdrantClient:
    return AsyncQdrantClient(url=str(config.qdrant.url), timeout=int(config.qdrant.timeout_seconds))


def build_policy_index(config: KnowledgeConfig, client: AsyncQdrantClient) -> PolicyIndex:
    embedder = FastEmbedEmbedder(
        dense_model=config.embedding.dense_model,
        sparse_model=config.embedding.sparse_model,
        cache_dir=config.embedding.cache_dir,
    )
    return PolicyIndex(client, config.qdrant.collection, embedder)
