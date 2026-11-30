"""Dense and sparse embeddings for hybrid search.

Dense vectors match by meaning, including Hindi questions against English text.
Sparse (BM25) vectors match exact terms such as "GST invoice".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fastembed import SparseTextEmbedding, TextEmbedding


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True, slots=True)
class EmbeddedText:
    dense: list[float]
    sparse: SparseVector


class Embedder(Protocol):
    """Blocking interface; callers run it off the event loop."""

    @property
    def dense_size(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[EmbeddedText]: ...

    def embed_query(self, text: str) -> EmbeddedText: ...


class FastEmbedEmbedder:
    """Local ONNX models via FastEmbed: no GPU and no network call per query."""

    def __init__(self, *, dense_model: str, sparse_model: str, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._dense = TextEmbedding(model_name=dense_model, cache_dir=str(cache_dir))
        self._sparse = SparseTextEmbedding(model_name=sparse_model, cache_dir=str(cache_dir))
        self._dense_size = int(self._dense.embedding_size)

    @property
    def dense_size(self) -> int:
        return self._dense_size

    def embed_documents(self, texts: list[str]) -> list[EmbeddedText]:
        dense_vectors = self._dense.passage_embed(texts)
        sparse_vectors = self._sparse.passage_embed(texts)
        return [
            EmbeddedText(
                dense=dense.tolist(),
                sparse=SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
            )
            for dense, sparse in zip(dense_vectors, sparse_vectors, strict=True)
        ]

    def embed_query(self, text: str) -> EmbeddedText:
        dense = next(iter(self._dense.query_embed(text)))
        sparse = next(iter(self._sparse.query_embed(text)))
        return EmbeddedText(
            dense=dense.tolist(),
            sparse=SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
        )
