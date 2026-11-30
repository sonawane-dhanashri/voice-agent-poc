"""Deterministic stand-in for the embedding models.

Each word maps to a fixed slot, so texts that share words get similar vectors.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from voice_agent.knowledge.embeddings import EmbeddedText, SparseVector

_WORD = re.compile(r"[a-z0-9]+")


def _slot(word: str, size: int) -> int:
    digest = hashlib.sha256(word.encode()).digest()
    return int.from_bytes(digest[:4], "big") % size


class FakeEmbedder:
    def __init__(self, dense_size: int = 256) -> None:
        self._dense_size = dense_size

    @property
    def dense_size(self) -> int:
        return self._dense_size

    def embed_documents(self, texts: list[str]) -> list[EmbeddedText]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> EmbeddedText:
        counts = Counter(_WORD.findall(text.lower()))

        dense = [0.0] * self._dense_size
        for word, count in counts.items():
            dense[_slot(word, self._dense_size)] += count
        norm = math.sqrt(sum(value * value for value in dense)) or 1.0

        sparse_weights: dict[int, float] = {}
        for word, count in counts.items():
            index = _slot(word, 2**20)
            sparse_weights[index] = sparse_weights.get(index, 0.0) + count

        return EmbeddedText(
            dense=[value / norm for value in dense],
            sparse=SparseVector(indices=list(sparse_weights), values=list(sparse_weights.values())),
        )
